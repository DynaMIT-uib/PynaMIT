"""Integrate small lower-potential fields before forming their energy.

Contract the actual scalar trial first. This distinguishes genuinely
small magnetic fields from cancellation in a previously assembled
unit-field Gram matrix. All sources and both directed pairings remain;
no modes are removed and no numerical energy is substituted into an ODE.
Repeat the quadrature on the identical fields to assess integration.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from magnetic_energy import load_potential_form
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from source_pairing import curve_pairing
from weak_potential_energy import potential_sources


def main():
    """Compare direct combined-field energy with saved unit pairings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--directions", type=Path, required=True)
    parser.add_argument("--lower-energy", type=Path, required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--kernel-order", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a fresh output; preserve earlier integration evidence.")
    started, provenance, reports = perf_counter(), {}, {}
    for path in (args.reference, args.directions):
        reports[path] = json.loads(path.with_suffix(".json").read_text())
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != reports[path]["sha256"]:
            parser.error(f"Changed input: {path}")
        provenance[str(path)] = digest
        provenance[str(path.with_suffix(".json"))] = hashlib.sha256(
            path.with_suffix(".json").read_bytes()
        ).hexdigest()
    parent = reports[args.reference]
    geometry_path = Path(parent["geometry"])
    geometry_hash = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    if geometry_hash != parent["provenance"][str(geometry_path)]:
        parser.error("Changed geometry.")
    with np.load(args.reference) as data:
        current = dict(data)
    saved, form_report = load_potential_form(
        args.lower_energy,
        current,
        parent["sha256"],
        geometry_hash,
        lower=True,
        reuse=True,
        provenance=provenance,
    )
    original_hash = (
        form_report["reference_sha256"]
        if "reference_sha256" in form_report
        else form_report["provenance"][form_report["options"]["reference"]]
    )
    if reports[args.directions]["reference_sha256"] != original_hash:
        parser.error("Directions must use the same potential trial as the saved energy.")
    trial = {k.removeprefix("trial_"): v for k, v in current.items() if k.startswith("trial_")}
    count = int(trial["upper_interface_start"])
    with np.load(args.directions) as data:
        amplitudes = data["lower_potential_amplitudes"]
    np.testing.assert_array_equal(saved["potential_amplitudes"][:, :count], np.eye(count))
    projected = amplitudes.T @ saved["gram"][:count, :count] @ amplitudes
    del saved, current
    points, tangents, charges, _ = potential_sources(
        trial,
        load_tube_geometry(geometry_path),
        amplitudes,
        order=args.order,
        longitudes=args.longitudes,
        degree=1,
        radial_source="continuous",
    )
    curves = (
        points.reshape(-1, args.longitudes, 3),
        tangents.reshape(-1, args.longitudes, 3),
        charges.reshape(-1, args.longitudes, amplitudes.shape[1]),
    )
    direct = curve_pairing(
        curves,
        curves,
        radius=INNER,
        order=args.kernel_order,
        checkpoint=args.output.with_suffix(".parts") / "free.npz",
    )
    np.savez_compressed(args.output, direct=direct, projected=projected, amplitudes=amplitudes)
    for path in (
        geometry_path,
        Path(__file__),
        Path(__file__).with_name("magnetic_energy.py"),
        Path(__file__).with_name("weak_potential_energy.py"),
        Path(__file__).with_name("potential_source_energy.py"),
        Path(__file__).with_name("source_pairing.py"),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        reference_sha256=parent["sha256"],
        geometry_sha256=geometry_hash,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        direct=direct.tolist(),
        projected=projected.tolist(),
        relative_frobenius_difference=float(
            np.linalg.norm(direct - projected) / np.linalg.norm(direct)
        ),
        raw_relative_reciprocity=float(np.linalg.norm(direct - direct.T) / np.linalg.norm(direct)),
        elapsed_seconds=perf_counter() - started,
        provenance=provenance,
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("provenance", "executed_source")}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
