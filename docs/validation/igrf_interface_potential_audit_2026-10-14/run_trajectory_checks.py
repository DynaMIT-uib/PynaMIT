"""Run the independent IGRF checks on one completed trajectory.

This is a reproducible experiment recipe, not an acceptance classifier.
Every child checks the same saved history hash. Stop on a failed command
or an unresolved energy matrix; never substitute an older trajectory.
Optional waiting connects this recipe to an already running assembly.
It does not launch another solve or alter its state.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    """Run the declared sequence without mixing histories or reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument(
        "--toroidal-source-energy",
        type=Path,
        help="Reuse a complete independently computed current form for all energy checks.",
    )
    parser.add_argument(
        "--wait-seconds",
        type=float,
        default=0,
        help="Maximum wait for the completed solve report.",
    )
    args = parser.parse_args()
    directory = Path(__file__).parent
    prefix = str(args.output_prefix)
    boundary = prefix + "-boundaries.json"
    normal = prefix + "-complete-normal-ribbons.json"
    surface_energy = prefix + "-whole-energy-surface12.json"
    jobs = [
        (
            "trace_checks.py",
            "boundaries",
            (
                "--degrees 64 96 --source-order 48 --ribbon-order 24 48 --green-order 104 "
                "--step 0.0002 --work-orders 24 32 --work-longitudes 256 "
                "--steady-potential-tests"
            ).split(),
        ),
        (
            "trace_currents.py",
            "volume-currents",
            (
                "--orders 64 96 --longitudes 224 --fractions 0.45 0.97 0.99999 "
                "--bands 12 24 48 64 80 96"
            ).split(),
        ),
        (
            "trace_projection_check.py",
            "complete-normal-ribbons",
            ["--checks", boundary]
            + "--orders --normal-orders 12 20 --ribbon-source-orders 8 12 --longitudes 192".split(),
        ),
        (
            "ribbon_components.py",
            "complete-current-ribbons",
            ["--complete-ribbons", normal]
            + (
                "--degrees 96 --complete-sheet-toroidal --volume-source-orders 18 24 "
                "--ribbon-order 48"
            ).split(),
        ),
        (
            "surface_energy_check.py",
            "whole-energy-surface12",
            "--order 12 --longitudes 128 --near-order 16 --split-harmonics".split()
            + ["--boundary-checks", boundary],
        ),
        (
            "trace_energy_check.py",
            "whole-energy-volume",
            "--degrees 96 --orders 48 64 --green-order 104 --toroidal-rule 20 20 320".split()
            + ["--boundary-checks", boundary, "--lower-energy-checks", surface_energy],
        ),
    ]
    individual = (
        "--degrees 64 96 --orders 48 64 --green-order 104 --work-orders 24 32 "
        "--longitudes 256 --surface-order 12 --surface-longitudes 128 --surface-near-orders 16 "
        "--toroidal-rule 20 20 320"
    ).split()
    jobs += [
        (
            "current_energy_check.py",
            "current-tests-observation12",
            individual
            + (
                "--current-indices 0 1 24 25 49 74 98 349 365 413 414 415 454 455 456 494 "
                "99 100 124 199 299 300 324 325 348 495 502 509 516"
            ).split(),
        ),
        (
            "current_energy_check.py",
            "lower-tests-observation12",
            individual + ["--lower-indices", "0", "1088", "1284", "1431", "1529"],
        ),
    ]
    for _, name, _ in jobs:
        if Path(prefix + "-" + name + ".json").exists():
            parser.error("A destination already exists; use a fresh output prefix.")
    report_path = args.history.with_suffix(".json")
    deadline = time.monotonic() + args.wait_seconds
    if not report_path.exists():
        print("Waiting for completed energy solve:", report_path, flush=True)
    while not report_path.exists():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            parser.error("No completed solve report within the requested wait.")
        time.sleep(min(30, remaining))
    report = json.loads(report_path.read_text())
    if not report.get("solved", False) or not report["energy_resolution"]["numerically_resolved"]:
        parser.error("The energy assembly did not produce a resolved trajectory.")
    with args.history.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != report["sha256"]:
        parser.error("Trajectory differs from its completed solve report.")
    print("Checking trajectory SHA-256:", digest, flush=True)
    for script, name, options in jobs:
        if args.toroidal_source_energy is not None and "--toroidal-rule" in options:
            index = options.index("--toroidal-rule")
            options = (
                options[:index]
                + ["--toroidal-source-energy", str(args.toroidal_source_energy)]
                + options[index + 4 :]
            )
        command = [
            sys.executable,
            str(directory / script),
            "--history",
            str(args.history),
            *options,
            "--output",
            prefix + "-" + name + ".json",
        ]
        print("Running", " ".join(command), flush=True)
        subprocess.run(command, check=True)
    print(
        "All check reports written. Their numerical acceptance still requires review.", flush=True
    )


if __name__ == "__main__":
    main()
