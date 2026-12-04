"""Run the outstanding volume controls on the frozen P256 history.

The completed derivative audit supplies the common finest evaluation,
not old-trajectory passes. Preserve its final signed row and source
hashes, then vary exactly one reconstruction control per new run.
Commands and exit statuses are recorded; existing partial results fail
explicitly instead of being overwritten. This is an ordinary resumable
diagnostic batch, not a background scheduler or a changed equation.
"""

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path
from time import perf_counter


def main():
    """Run missing checks, reusing verified completed reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--controls",
        nargs="+",
        default=["potential", "newton", "surface", "image", "remote", "ribbon", "flux"],
    )
    args = parser.parse_args()
    root = Path("docs/validation")
    reference_path = root / "mage_panel_green_P256_volume_Q16_2026-10-11.json"
    reference = json.loads(reference_path.read_text())
    assert reference["completed"]
    # The live endpoint driver gained surface-stencil reporting after
    # this volume audit. Use its exact executed archive, not a waived
    # hash check or an attribution to sources it did not execute.
    archived_driver = (
        root / "sources/mage_volume_Q16_2026-10-11/scripts/tools/check_lifted_endpoints.py"
    )
    executed_driver = Path("scripts/tools/check_lifted_endpoints.py").resolve()
    for item in reference["sources"]:
        path = Path(item["path"])
        if path == executed_driver:
            path = archived_driver.resolve()
            item["path"] = str(path)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], path
    reference["derived_from"] = dict(
        path=str(reference_path.resolve()),
        sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        source_archive="docs/validation/mage_panel_green_executed_sources_2026-10-11.tar.gz",
        relocated_source=str(executed_driver),
        verified_copy=str(archived_driver.resolve()),
        meaning="All numerical rows unchanged; exact executed source relocated from its archive.",
    )
    derivative = root / "mage_panel_green_P256_volume_derivatives_archived_2026-10-11.json"
    if derivative.exists():
        assert json.loads(derivative.read_text()) == reference
    else:
        derivative.write_text(json.dumps(reference, indent=2) + "\n")
    anchor = root / "mage_panel_green_P256_volume_anchor_2026-10-11.json"
    reference["volume"] = [
        next(row for row in reference["volume"] if row["derivative_step"] == 0.0004)
    ]
    reference["derived_from"]["selection"] = "unchanged derivative_step=0.0004 row"
    if anchor.exists():
        assert json.loads(anchor.read_text()) == reference
    else:
        anchor.write_text(json.dumps(reference, indent=2) + "\n")
    history = str(root / "mage_boundary_lifting_energy_refinement_2026-10-08.npz")
    extension = str(root / "mage_panel_green_P256_history_2026-10-11.npz")
    endpoint = [
        sys.executable,
        str(archived_driver),
        history,
        "--upper-extension",
        extension,
        "--upper-degree",
        "192",
        "--normal-degrees",
        "5120",
        "--volume",
        "--derivative-steps",
        "0.0004",
        "--theta-intervals",
        "8",
        "--ribbon-order",
        "16",
        "--flux-order",
        "48",
        "--surface-order",
        "160",
        "--image-order",
        "64",
        "--image-degree",
        "64",
        "--current-cache-size",
        "1024",
    ]
    potential = [
        sys.executable,
        "scripts/tools/check_lifted_potential_controls.py",
        history,
        str(anchor),
        "--upper-extension",
        extension,
    ]
    jobs = {
        "potential": [("potential", potential + ["--normal-degrees", "3072", "4096", "5120"])],
        "newton": [("newton", potential + ["--tolerances", "1e-7", "1e-8", "1e-9"])],
    }
    for name, option, levels in (
        ("surface", "--surface-order", (80, 120)),
        ("image", "--image-order", (32, 48)),
        ("remote", "--image-degree", (32, 48)),
        ("ribbon", "--ribbon-order", (8, 12)),
        ("flux", "--flux-order", (24, 32)),
    ):
        jobs[name] = []
        for value in levels:
            command = endpoint.copy()
            command[command.index(option) + 1] = str(value)
            jobs[name].append((f"{name}{value}", command))
    unknown = set(args.controls) - jobs.keys()
    if unknown:
        parser.error(f"Unknown controls: {sorted(unknown)}")
    started = perf_counter()
    manifest = dict(
        completed=False,
        full_model_accepted=False,
        scope=__doc__,
        controls=args.controls,
        anchor=str(anchor),
        runs=[],
        sources=[
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in (Path(__file__), reference_path, anchor)
        ],
    )
    record = root / "mage_panel_green_P256_volume_batch_2026-10-11.json"
    for control in args.controls:
        for name, command in jobs[control]:
            output = root / f"mage_panel_green_P256_volume_{name}_2026-10-11.json"
            command += ["--output", str(output)]
            row = dict(
                control=control, command=shlex.join(command), output=str(output), status="running"
            )
            manifest["runs"].append(row)
            record.write_text(json.dumps(manifest, indent=2) + "\n")
            print("Volume control", name, "started", perf_counter() - started, flush=True)
            if output.exists():
                saved = json.loads(output.read_text())
                assert saved["completed"], f"Preserve and inspect the incomplete report {output}"
                for item in saved["sources"]:
                    assert (
                        hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest()
                        == item["sha256"]
                    ), item["path"]
                row["status"] = "reused_completed"
            else:
                with output.with_suffix(".log").open("x") as log:
                    result = subprocess.run(
                        command, stdout=log, stderr=subprocess.STDOUT, check=False
                    )
                row["exit_code"] = result.returncode
                row["status"] = "completed" if result.returncode == 0 else "failed"
                record.write_text(json.dumps(manifest, indent=2) + "\n")
                if result.returncode:
                    raise RuntimeError(
                        f"Control {name} failed; inspect {output.with_suffix('.log')}"
                    )
            row["elapsed_seconds"] = perf_counter() - started
            print("Volume control", name, row["status"], row["elapsed_seconds"], flush=True)
            record.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest["completed"] = True
    record.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
