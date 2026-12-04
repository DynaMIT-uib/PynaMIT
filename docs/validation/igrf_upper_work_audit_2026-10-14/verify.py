"""Replay saved-map solves, check them and archive their sources."""

import hashlib
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
from xml.etree import ElementTree

import numpy as np


def main():
    """Record numerical identity separately from physical acceptance."""
    folder = Path(__file__).parent
    output = folder / "verification.json"
    if output.exists():
        raise FileExistsError(output)
    scratch = Path(tempfile.mkdtemp(prefix="igrf-upper-replay-"))
    env = dict(
        os.environ,
        PYTHONPATH=".:src:../kompe/src",
        VECLIB_MAXIMUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MPLCONFIGDIR="/private/tmp/pynamit-validation-mpl",
    )
    commands = []

    def run(arguments):
        print("Verifying: " + " ".join(map(str, arguments)), flush=True)
        started = time.perf_counter()
        result = subprocess.run(
            list(map(str, arguments)),
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        commands.append(
            dict(
                arguments=list(map(str, arguments)),
                exit_code=result.returncode,
                seconds=time.perf_counter() - started,
                output=result.stdout,
            )
        )
        (folder / "verification-commands.json").write_text(json.dumps(commands, indent=2) + "\n")
        if result.returncode:
            (folder / "verification-failure.json").write_text(
                json.dumps(commands, indent=2) + "\n"
            )
            raise RuntimeError(result.stdout)

    python = sys.executable
    run(
        [
            python,
            "scripts/tools/check_igrf_boundary_work.py",
            "--history",
            "docs/validation/igrf_work_audit_2026-10-14/regular-cap-q16.npz",
            "--options",
            "docs/validation/igrf_grazing_audit_2026-10-14/loaded-n8.json",
            "--geometry",
            "docs/validation/igrf_trace_audit_2026-10-13/geometry.npz",
            "--probes",
            "docs/validation/igrf_curve_audit_2026-10-14/combined.probes.npz",
            "--probe-options",
            "docs/validation/igrf_grazing_audit_2026-10-14/fresh-probes.json",
            "--domain",
            "upper",
            "--order",
            16,
            "--longitudes",
            48,
            "--source-order",
            16,
            "--load-maps",
            folder / "upper-q16.loads.npz",
            "--output",
            scratch / "upper-q16.json",
        ]
    )
    run(
        [
            python,
            folder / "resolve_upper.py",
            "--history",
            scratch / "upper-q16.npz",
            "--loads",
            folder / "upper-q16.loads.npz",
            "--degree",
            16,
            "--output",
            scratch / "enriched-q16-n16.json",
        ]
    )
    run(
        [
            python,
            folder / "resolve_grazing.py",
            "--history",
            scratch / "enriched-q16-n16.npz",
            "--loads",
            folder / "upper-q16.loads.npz",
            "--lift-maps",
            folder / "transmission-q16.maps.npz",
            "--output",
            scratch / "transmission-q16-n16.json",
        ]
    )
    replay = {}
    for name in ("upper-q16", "enriched-q16-n16", "transmission-q16-n16"):
        original, repeated = (
            dict(np.load(folder / (name + ".npz"))),
            dict(np.load(scratch / (name + ".npz"))),
        )
        assert original.keys() == repeated.keys()
        for key in original:
            np.testing.assert_array_equal(original[key], repeated[key], err_msg=f"{name}/{key}")
        replay[name] = dict(identical_arrays=sorted(original), exact=True)
    sources = [
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("tests/test_igrf_boundary_work.py"),
        *folder.glob("*.py"),
    ]
    # The selected Ruff checks cover edited files, not unrelated audit
    # code inherited from earlier experiments.
    edited = [
        Path("scripts/tools") / f"check_igrf_{name}.py"
        for name in ("boundary_work", "curve_quadrature", "source_solve", "upper_space")
    ]
    edited += [Path("tests/test_igrf_boundary_work.py"), *folder.glob("*.py")]
    run([python, "-m", "ruff", "check", *edited])
    run([python, "-m", "ruff", "format", "--check", *edited])
    run(
        [
            python,
            "-m",
            "pytest",
            "-q",
            "tests/test_igrf_boundary_work.py",
            "tests/test_igrf_source_solve.py",
            "tests/test_igrf_tube_field.py",
            "tests/test_igrf_boundary_field.py",
            "-o",
            "junit_family=legacy",
            "--junitxml=" + str(folder / "verified-tests.xml"),
        ]
    )
    run(
        [
            python,
            "-m",
            "sphinx",
            "-W",
            "--keep-going",
            "-b",
            "html",
            "docs/source",
            scratch / "docs",
        ]
    )
    sources += [
        *Path("src/pynamit").rglob("*.py"),
        *Path("tests").glob("test_igrf_*.py"),
        Path("tests/conftest.py"),
        Path("pyproject.toml"),
        Path("AGENTS.md"),
        Path("tests/README.md"),
        Path("docs/source/igrf_validation.rst"),
        folder / "README.rst",
    ]
    sources = sorted(set(sources))
    archive = folder / "sources.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        for path in sources:
            bundle.add(path, arcname=str(path.resolve().relative_to(Path.cwd())), recursive=False)
    test_results = (
        ElementTree.parse(folder / "verified-tests.xml").getroot().find("testsuite").attrib
    )
    output.write_text(
        json.dumps(
            dict(
                full_model_accepted=False,
                replay=replay,
                tests=test_results,
                commands=commands,
                python=platform.python_version(),
                packages={
                    p: version(p)
                    for p in ("numpy", "scipy", "jax", "ppigrf", "pytest", "ruff", "sphinx")
                },
                sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                source_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                scope="Exact saved-map replay and regression checks; not full physical or energy-uncertainty acceptance. Kompe is provided by the adjacent checkout.",
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(dict(replays=list(replay), tests=test_results, report=str(output))), flush=True
    )


if __name__ == "__main__":
    main()
