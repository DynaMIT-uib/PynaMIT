"""Complete a crossed steady comparison and its physical checks.

Wait for the explicitly named boundary preparations, solve joint,
current-only and potential-only cases, then observe them together.
For a one-sector extension, --joint-only skips redundant crossed cases.
An unmet solve tolerance is recorded, not relabelled as acceptance.
This runner does not launch a magnetic-energy or dynamic validation.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from lower_work_fields import digest
from steady_check import read_steady


def main():
    """Keep a finite workflow explicit and stop on numerical failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--lower-work", type=Path, required=True)
    parser.add_argument("--upper-work", type=Path, required=True)
    parser.add_argument("--parent-preconditioner", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--joint-only", action="store_true")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--tolerance", type=float, default=1e-13)
    args = parser.parse_args()
    base, prefix = Path(__file__).parent, args.output_prefix
    prepared = json.loads(args.preparation.read_text())
    lower = json.loads((args.lower_work / "inputs.json").read_text())
    upper = json.loads((args.upper_work / "inputs.json").read_text())
    with np.load(args.preparation.with_suffix(".npz")) as z:
        lower_count = len(z["added_current"]) + len(z["added_lower_potential"])
    batches = (lower_count + lower["batch_size"] - 1) // lower["batch_size"]
    lower_files = [args.lower_work / f"lower-{i:03d}.json" for i in range(batches)]
    upper_files = [args.upper_work / f"upper-{i:03d}.json" for i in range(upper["upper_rule"][1])]
    started, deadline = time.monotonic(), time.monotonic() + 6 * 3600
    previous = None
    while True:
        counts = sum(p.exists() for p in lower_files), sum(p.exists() for p in upper_files)
        if counts != previous:
            print("Preparation", counts, "of", (len(lower_files), len(upper_files)), flush=True)
            previous = counts
        if (
            counts == (len(lower_files), len(upper_files))
            and (args.upper_work / "upper-indices.npz").exists()
        ):
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("The named preparation did not complete within six hours.")
        time.sleep(20)
    if shutil.disk_usage(base).free < 8 * 1024**3:
        raise OSError("Preserve evidence: the solves need at least 8 GiB of free disk space.")
    paths = [
        args.preparation,
        args.preparation.with_suffix(".npz"),
        args.parent_preconditioner,
        Path(__file__),
        base / "balanced_steady_solve.py",
        base / "steady_validation.py",
    ]
    provenance = {str(p): digest(p) for p in paths}
    outputs = {}
    for case in ("joint",) if args.joint_only else ("joint", "current", "potential"):
        output = prefix.with_name(prefix.name + "-" + case + ".json")
        outputs[case] = output
        if output.exists():
            _, _, saved = read_steady(output.with_suffix(".npz"))
            if saved["case"] != case or saved["provenance"][str(args.preparation)] != digest(
                args.preparation
            ):
                raise ValueError("The existing result belongs to a different comparison.")
            print("Reusing completed", case, flush=True)
            continue
        command = [
            sys.executable,
            "-u",
            str(base / "balanced_steady_solve.py"),
            "--preparation",
            str(args.preparation),
            "--lower-work",
            str(args.lower_work),
            "--upper-work",
            str(args.upper_work),
            "--parent-preconditioner",
            str(args.parent_preconditioner),
            "--border",
            str(prefix.with_name(prefix.name + "-border.npz")),
            "--case",
            case,
            "--iterations",
            str(args.iterations),
            "--tolerance",
            str(args.tolerance),
            "--output",
            str(output),
        ]
        print("Solving", case, flush=True)
        if case != "joint":
            command += ["--seed-solve", str(outputs["joint"])]
        subprocess.run(command, check=True)
    output = prefix.with_name(prefix.name + "-validation.json")
    if output.exists():
        raise FileExistsError("Preserve the completed or partial independent observer.")
    subprocess.run(
        [
            sys.executable,
            "-u",
            str(base / "steady_validation.py"),
            "--steady",
            str(outputs["joint"].with_suffix(".npz")),
            "--parent",
            prepared["steady"],
            "--coordinates",
            str(args.preparation.with_suffix(".npz")),
            "--comparisons",
            *(str(p.with_suffix(".npz")) for name, p in outputs.items() if name != "joint"),
            "--output",
            str(output),
        ],
        check=True,
    )
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed workflow source: {path}")
    summary = dict(
        scope=__doc__,
        completed_steady_comparison=True,
        full_model_accepted=False,
        dynamic_solve=False,
        outputs={k: str(v) for k, v in outputs.items()},
        validation=str(output),
        provenance=provenance,
        elapsed_seconds=time.monotonic() - started,
    )
    prefix.with_name(prefix.name + "-run.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        "Completed crossed steady comparison; physical acceptance still requires assessment.",
        flush=True,
    )


if __name__ == "__main__":
    main()
