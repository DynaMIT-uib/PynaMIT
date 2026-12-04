"""Refine magnetic evaluation on fixed histories, without a new solve.

Export the actual states and rates to the existing contracted-field
volume and energy checks. Integrate only these ten fields, not all
5997 unit coordinates. The new disjoint harmonic band changes neither
physical source amplitudes nor the saved trajectory. It tests whether
the Faraday discrepancy depends on the magnetic observer separately
from the time evolution. These checkpoints also retain all energy
cross terms; they do not constitute full physical acceptance.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def main():
    """Run the three separately checkable reconstruction stages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--degree", type=int, default=96)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--first-sphere-only",
        action="store_true",
        help="Time one source sphere before the full preparation.",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive number of source workers.")
    report = json.loads(args.history.with_suffix(".json").read_text())
    reference, energy = (Path(report["options"][k]) for k in ("reference", "energy"))
    er = json.loads(energy.with_suffix(".json").read_text())
    parent = json.loads(reference.with_suffix(".json").read_text())
    paths = [args.history, reference, energy]
    provenance = {}
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = report["sha256"] if path == args.history else report["provenance"][str(path)]
        if digest != expected:
            parser.error(f"Changed input: {path}")
        provenance[str(path)] = digest
    with np.load(reference) as saved:
        first = (
            int(saved["trial_upper_interface_start"])
            + saved["trial_upper_potential_coordinates"].shape[-1]
        )
    with np.load(args.history) as saved:
        amplitudes = np.column_stack((saved["state"].T, saved["rate"].T))
        times = saved["times"]
    with np.load(energy) as saved:
        low = int(saved["energy_degree"]) + 1
    if args.degree < low:
        parser.error("The new band must extend the saved magnetic reconstruction.")
    prefix, directory = str(args.output_prefix), Path(__file__).parent
    fields = Path(prefix + "-fields.npz")
    if fields.exists():
        old = json.loads(fields.with_suffix(".json").read_text())
        if (
            old["provenance"] != provenance
            or old["sha256"] != hashlib.sha256(fields.read_bytes()).hexdigest()
        ):
            parser.error("Existing probe fields have changed or belong to another history.")
        with np.load(fields) as saved:
            np.testing.assert_array_equal(saved["state_amplitudes"], amplitudes)
    else:
        np.savez_compressed(
            fields, state_amplitudes=amplitudes, field_amplitudes=amplitudes[first:], times=times
        )
        fields.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    reference_sha256=parent["sha256"],
                    history_sha256=report["sha256"],
                    geometry_sha256=report["geometry_sha256"],
                    provenance=provenance,
                    sha256=hashlib.sha256(fields.read_bytes()).hexdigest(),
                    columns="All states followed by all ODE rates, in saved time order.",
                    executed_source=Path(__file__).read_text(),
                ),
                indent=2,
            )
            + "\n"
        )
    sources, currents, mixed = (
        Path(prefix + s) for s in ("-sources.npz", "-current.npz", "-mixed.npz")
    )
    commands = [
        [
            "volume_sources.py",
            "--reference",
            reference,
            "--geometry",
            parent["geometry"],
            "--degree",
            args.degree,
            "--min-degree",
            low,
            "--radial-order",
            40,
            "--source-order",
            80,
            "--longitudes",
            256,
            "--field-amplitudes",
            fields,
            "--output",
            sources,
        ],
        [
            "poloidal_energy.py",
            "--sources",
            sources,
            "--radial-order",
            80,
            "--green-order",
            112,
            "--reference-current-field",
            er["options"]["current_energy"],
            "--check-radii",
            1.1,
            1.25,
            1.45,
            "--check-source-order",
            96,
            "--output",
            currents,
        ],
        [
            "energy_band_check.py",
            "--reference",
            reference,
            "--fields",
            fields,
            "--baseline",
            energy,
            "--current-band",
            currents,
            "--order",
            96,
            "--lower-order",
            24,
            "--source-order",
            80,
            "--longitudes",
            256,
            "--output",
            mixed,
        ],
    ]

    def run(command):
        script, *options = command
        subprocess.run([sys.executable, str(directory / script), *map(str, options)], check=True)

    # Establish the immutable source manifest before parallel writers.
    # Each worker owns disjoint sphere files; completed spheres are
    # reused by the existing hash-checked checkpoint implementation.
    run(commands[0] + ["--radial-indices", 0])
    if args.first_sphere_only:
        return
    jobs = [
        commands[0] + ["--radial-indices", *range(1 + i, 40, args.workers)]
        for i in range(min(args.workers, 39))
    ]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, jobs))
    for command in commands:
        run(command)


if __name__ == "__main__":
    main()
