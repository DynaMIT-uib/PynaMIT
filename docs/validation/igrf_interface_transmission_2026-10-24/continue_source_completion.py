"""Re-solve after source refinement and check the same history.

Either wait for the full coupling assembly, or rebuild the lower
potential or current-coupling form with relative-longitude quadrature.
Assemble explicit potential/current components using independent maps.
Then re-solve from the same equilibrium and independently integrate
magnetic rates and boundary electric work on THAT trajectory.
Save an initial signed balance before the finer integration controls.
Stop on failed stages, unresolved energy or insufficient disk space;
never overwrite existing evidence or repair eigenvalues.

This is an experiment recipe, not a public workflow or job scheduler.
Run with the PynaMIT environment and repository PYTHONPATH. Serial
assembly uses eight native threads. Python-threaded field checks use
one: concurrent GEMMs with native parallelism corrupt results with
the local OpenMP OpenBLAS build (see check_blas_concurrency.py).
The relative-current assembly uses four longitude workers and one
native BLAS thread; other serial preparations retain eight.
With --full-checks, either relative-quadrature recipe checks off-test
boundaries, ribbons and energy. Otherwise stop after the retained
equations so their discrepancies can be investigated before expensive
follow-on work. Completion is not acceptance: compare refinements and
account for their shared source forms and harmonic truncation.
--dry-run prints the recipe without waiting or writing files.
--relative-current --pilot logs one new volume slice and stops;
it does not assemble a new complete energy or evolve a trajectory.
After a stopped run, --resume-at OUTPUT_NAME reuses completed earlier
artifacts and appends to the selected stage's log. Its own numerical
checkpoints decide what work can resume. Never launch two writers to
the same outputs. Source sampling still repeats before matrix restart.
"""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path


def main():
    """Run the explicit experiment once, preserving every stage log."""
    parser = argparse.ArgumentParser(description=__doc__)
    preparation = parser.add_mutually_exclusive_group(required=True)
    preparation.add_argument("--coupling-pid", type=int)
    preparation.add_argument("--relative-potential", action="store_true")
    preparation.add_argument(
        "--relative-current",
        action="store_true",
        help="Correct the current coupling; reuse the completed relative-potential form.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Log one current-coupling slice and stop before the full rebuild.",
    )
    parser.add_argument(
        "--full-checks",
        action="store_true",
        help="Opt into off-test boundaries, ribbons and energy after reviewing retained equations.",
    )
    parser.add_argument(
        "--resume-at",
        metavar="OUTPUT_NAME",
        help="After the old run stops, start at this output basename from --dry-run.",
    )
    args = parser.parse_args()
    relative = args.relative_potential or args.relative_current
    if args.pilot and (not args.relative_current or args.full_checks):
        parser.error("The bounded pilot requires --relative-current without --full-checks.")
    if args.full_checks and not relative:
        parser.error("Full checks belong to the relative-quadrature recipes.")
    resume_at = args.resume_at
    if resume_at is not None and Path(resume_at).name != resume_at:
        parser.error("Use an output basename from --dry-run, not a directory path.")
    if args.coupling_pid is not None and args.coupling_pid < 1:
        parser.error("Use the positive PID of the running coupling assembly.")
    print("Validation runner PID:", os.getpid(), flush=True)
    root = Path(__file__).resolve().parents[3]
    os.chdir(root)
    directory = Path(__file__).resolve().parent.relative_to(root)
    stem = f"{directory}/regional-closed-m28"
    reference = f"{stem}-cap-m20-complete.npz"
    coupling = f"{stem}-lower-current-full-q16-s40-n128-near2048-f48.npz"
    previous = f"{stem}-magnetic-energy-shear-poisson-l96.npz"
    completed = f"{stem}-magnetic-energy-near-source-l96.npz"
    history_stem = f"{stem}-dynamic-near-source-l96"
    lower = f"{stem}-lower-shear-q12-n384-k336-t80.npz"
    if relative:
        lower = f"{stem}-lower-relative-q16-n192-r96-t80.npz"
        completed = f"{stem}-magnetic-energy-relative-potential-l96.npz"
        history_stem = f"{stem}-dynamic-relative-potential-l96"
    if args.relative_current:
        coupling = f"{stem}-lower-current-relative-q16-n256-s40-r96-f48-20261104.npz"
        previous = completed
        completed = f"{stem}-magnetic-energy-relative-current-l96.npz"
        history_stem = f"{stem}-dynamic-relative-current-l96"
    history = f"{history_stem}.npz"
    weak = f"{history_stem}-magnetic-weak.json"
    current = f"{history_stem}-current-q16-n256-s40-n128-f48.npz"
    columns = (784, 785, 786, 795, 796, 807, 808, 823, 824, 831, 832)
    if (
        not args.dry_run
        and resume_at is None
        and (Path(completed).exists() or Path(completed).with_suffix(".json").exists())
    ):
        raise FileExistsError(completed)

    def space_check():
        # Keep 20 GiB in reserve. The focused current rebuild reuses
        # all other forms: comparable coupling/energy outputs total
        # about 1.1 GiB. Allow four GiB for each of its stages, eight
        # for potential rebuilding or the broader energy checks.
        required = 24 if args.relative_current and not args.full_checks else 28
        free = shutil.disk_usage(root).free / 2**30
        if free < required:
            raise RuntimeError(f"Only {free:.1f} GiB free; need {required} GiB before continuing.")
        return free

    def wait_for(filename, pid):
        if args.dry_run or args.resume_at is not None:
            return
        path = Path(filename)
        print("Waiting for preparation:", path, "PID", pid, flush=True)
        # Wait for process exit, not a possibly half-written final JSON.
        while True:
            space_check()
            try:
                # Signal zero never stops a job.
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(30)
        if not (path.exists() and path.with_suffix(".json").exists()):
            raise RuntimeError(f"Preparation exited without complete output: {path}")
        print("Preparation complete:", path, flush=True)

    def run(script, output, *arguments, blas_threads=8):
        nonlocal resume_at
        if resume_at is not None and Path(output).name != resume_at:
            if not args.dry_run:
                path = Path(output)
                report = json.loads(path.with_suffix(".json").read_text())
                if report.get("complete") is False:
                    raise ValueError(f"Cannot skip incomplete stage: {path}")
                data = path.with_suffix(".npz")
                expected = (
                    report["sha256"]
                    if path.suffix == ".npz"
                    else report.get("provenance", {}).get(str(data))
                )
                if expected is not None:
                    with data.open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                            raise ValueError(f"Changed completed stage: {data}")
            print("Reuse earlier stage:", output, flush=True)
            return
        resume_at = None
        command = [
            sys.executable,
            "-X",
            "faulthandler",
            "-u",
            str(directory / script),
            *map(str, arguments),
        ]
        command += ["--output", output]
        environment = os.environ.copy()
        overrides = dict.fromkeys(
            ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"),
            str(blas_threads),
        )
        environment.update(overrides)
        printed = ["env", *(f"{key}={value}" for key, value in overrides.items()), *command]
        print(shlex.join(printed), flush=True)
        if args.dry_run:
            return
        print("Free GiB:", round(space_check(), 1), flush=True)
        if Path(output).exists() or Path(output).with_suffix(".json").exists():
            raise FileExistsError(output)
        with Path(output).with_suffix(".log").open("a" if args.resume_at else "x") as log:
            log.write(shlex.join(printed) + "\n")
            log.flush()
            before = time.monotonic()
            subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, env=environment, check=True
            )
        if "--stop-after-volume-slices" in arguments:
            print("Pilot checkpoint:", Path(output).with_suffix(".progress.npz"), flush=True)
        else:
            print("Completed:", output, flush=True)
        print(
            "Stage exited successfully; seconds:", round(time.monotonic() - before, 1), flush=True
        )

    if relative:
        fields = f"{stem}-magnetic-fields-l96.npz"
    if args.relative_potential:
        run(
            "weak_potential_energy.py",
            lower,
            "--fields",
            fields,
            "--all-potentials",
            "--order",
            16,
            "--longitudes",
            192,
            "--relative-order",
            96,
            "--tied-source-order",
            80,
            "--degree",
            96,
        )
    elif args.relative_current:
        run(
            "lower_current_coupling.py",
            coupling,
            "--reference",
            reference,
            "--energy",
            previous,
            "--potential-order",
            16,
            "--potential-longitudes",
            256,
            "--tied-order",
            80,
            "--source-order",
            40,
            "--relative-order",
            96,
            "--workers",
            4,
            "--along-order",
            48,
            "--sheet-pairing",
            f"{stem}-lower-current-full-q16-s40-n128-near2048-f48.npz",
            *(["--stop-after-volume-slices", 1] if args.pilot else []),
            blas_threads=1,
        )
        if args.pilot:
            print(
                "Dry run only; no work was launched."
                if args.dry_run
                else "Pilot stopped; full assembly, re-solve and physical validation were not run.",
                flush=True,
            )
            return
    else:
        wait_for(coupling, args.coupling_pid)
        fields = f"{stem}-near-source-field-maps.npz"
        run("magnetic_fields.py", fields, "--reference", reference, "--energy", previous)
    run(
        "source_completed_energy.py",
        completed,
        "--fields",
        fields,
        "--lower-energy",
        lower,
        "--upper-free-energy",
        f"{stem}-upper-shear-q48-n256-k160.npz",
        "--current-energy",
        f"{stem}-current-field-l96-r40.npz",
        "--coupling",
        coupling,
    )
    # evolve() rejects nonpositive/unresolved energy before propagating.
    # Replacing the coupling does not authorize repairs to other terms.
    run("dynamic_history.py", history, "--reference", reference, "--energy", completed)
    run(
        "dynamic_weak_check.py",
        weak,
        "--history",
        history,
        "--columns",
        *columns,
        "--projection-order",
        24,
        "--projection-longitudes",
        256,
    )
    # Contract all saved rates before integration. This small diagnostic
    # is not a second whole-trial assembly. Its sheets are independently
    # integrated; the adaptive volume sums below replace its fixed rule.
    run(
        "lower_current_coupling.py",
        current,
        "--reference",
        reference,
        "--energy",
        completed,
        "--history",
        history,
        "--columns",
        *columns,
        "--free-potential-form",
        "poisson",
        "--potential-order",
        16,
        "--potential-longitudes",
        256,
        "--tied-order",
        80,
        "--source-order",
        40,
        "--source-longitudes",
        128,
        "--along-order",
        48,
    )
    # Both passes use the NEW history and every along-line slice. Change
    # potential, electric and current integration, not the fields.
    # Along-line order 48 and harmonic degree 96 stay fixed;
    # agreement here cannot certify those two resolution directions.
    for label, potential_order, electric_n, electric_source, current_order, rtol in (
        ("initial", 12, 96, 24, 40, 1e-6),
        ("refined", 16, 192, 32, 64, 1e-8),
    ):
        potential = f"{history_stem}-potential-{label}.json"
        electric = f"{history_stem}-electric-{label}.json"
        # The observer integrates the same kernel adaptively, rather
        # than reusing the fixed Gauss rule used to build the new H.
        potential_rule = (
            ["--longitudes", 192, "--relative-tolerance", 1e-10, "--absolute-tolerance", 1e-16]
            if relative
            else ["--longitudes", 384, "--kernel-order", 336]
        )
        run(
            "dynamic_potential_pairing.py",
            potential,
            "--history",
            history,
            "--fields",
            fields,
            "--columns",
            *columns,
            "--order",
            potential_order,
            *potential_rule,
            "--tied-source-order",
            80,
        )
        run(
            "dynamic_weak_check.py",
            electric,
            "--history",
            history,
            "--columns",
            *columns,
            "--projection-order",
            24,
            "--projection-longitudes",
            256,
            "--electric-order",
            12,
            "--electric-longitudes",
            electric_n,
            "--source-order",
            electric_source,
            "--workers",
            4,
            blas_threads=1,
        )
        volumes = []
        for region in ("closed", "cap"):
            output = f"{history_stem}-relative-{region}-{label}.json"
            run(
                "volume_current_pairing.py",
                output,
                "--fixed-pairing",
                current,
                "--region",
                region,
                "--fractions",
                *range(48),
                "--potential-longitudes",
                128,
                "--source-order",
                current_order,
                "--rtol",
                rtol,
                blas_threads=2,
            )
            volumes.append(output)
        balance = f"{history_stem}-faraday-{label}.json"
        run(
            "dynamic_faraday_balance.py",
            balance,
            "--potential-report",
            potential,
            "--current-pairing",
            current,
            "--electric-report",
            electric,
            "--volume-reports",
            *volumes,
        )
        if not args.dry_run:
            print("Independent Faraday balance ready (not acceptance):", balance, flush=True)
    if relative and args.full_checks:
        run(
            "dynamic_patch_checks.py",
            f"{history_stem}-lower-patches.json",
            "--history",
            history,
            "--rules",
            "12:24",
            "24:32",
            "--flux-order",
            32,
            "--workers",
            4,
            blas_threads=1,
        )
        run(
            "dynamic_upper_checks.py",
            f"{history_stem}-upper-patches.json",
            "--history",
            history,
            "--orders",
            12,
            24,
            "--source-order",
            32,
        )
        run(
            "dynamic_ribbon_checks.py",
            f"{history_stem}-ribbons.json",
            "--history",
            history,
            "--degrees",
            64,
            96,
            "--orders",
            12,
            24,
            "--source-order",
            32,
        )
        for order in (80, 120):
            volume = f"{history_stem}-volume-energy-q{order}.npz"
            run(
                "dynamic_volume_energy.py",
                volume,
                "--history",
                history,
                "--lower-current-pairing",
                coupling,
                "--order",
                order,
                "--green-order",
                112,
            )
        # The boundary work does not depend on radial energy quadrature.
        # Evaluate it once, compare with the finer volume report, and
        # use the two volume reports to assess radial uncertainty.
        run(
            "dynamic_boundary_power.py",
            f"{history_stem}-boundary-power.json",
            "--history",
            history,
            "--volume-report",
            f"{history_stem}-volume-energy-q120.json",
            "--rules",
            "12:96:24",
            "16:192:32",
            "--workers",
            4,
            blas_threads=1,
        )
    if resume_at is not None:
        parser.error(f"No stage produces {resume_at}; inspect --dry-run outputs.")
    if args.dry_run:
        print("Dry run only; no work was launched.", flush=True)
        return
    print(
        "Recipe complete, not model acceptance. Compare independent balances and their "
        "refinements; shared source forms and unresolved resolution directions remain.",
        flush=True,
    )


if __name__ == "__main__":
    main()
