"""Verify saved-map replay, tests and documentation for this audit."""

import hashlib
import json
import os
import platform
import runpy
import subprocess
import sys
import tarfile
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree

import numpy as np
from scripts.tools.check_igrf_loaded import source_profile


def main():
    """Record reproducibility separately from physical acceptance."""
    folder = Path(__file__).parent
    output = folder / "verification.json"
    if output.exists():
        raise FileExistsError(output)
    scratch = Path(tempfile.mkdtemp(prefix="igrf-ribbon-replay-"))
    commands = []
    env = dict(
        os.environ,
        PYTHONPATH=".:src:../kompe/src",
        VECLIB_MAXIMUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MPLCONFIGDIR="/private/tmp/pynamit-validation-mpl",
    )

    def run(command):
        print("Verifying: " + " ".join(map(str, command)), flush=True)
        start = perf_counter()
        result = subprocess.run(
            list(map(str, command)),
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        commands.append(
            dict(
                command=list(map(str, command)),
                returncode=result.returncode,
                elapsed_seconds=perf_counter() - start,
                output=result.stdout,
            )
        )
        (folder / "verification-commands.json").write_text(json.dumps(commands, indent=2) + "\n")
        if result.returncode:
            raise RuntimeError(result.stdout)

    for name, region, angle, longitude in (
        ("cap-q12-s24", "cap", 0.4, 0.7),
        ("closed-q12-s24", "closed", 0.8, 1.3),
    ):
        run(
            [
                sys.executable,
                "scripts/tools/check_igrf_ribbon_history.py",
                "--geometry",
                "docs/validation/igrf_trace_audit_2026-10-13/geometry.npz",
                "--history",
                "docs/validation/igrf_upper_work_audit_2026-10-14/transmission-q16-n16.npz",
                "--region",
                region,
                "--angle",
                angle,
                "--longitude",
                longitude,
                "--order",
                12,
                "--source-order",
                24,
                "--segments",
                256,
                "--maps",
                folder / (name + ".maps.npz"),
                "--output",
                scratch / (name + ".json"),
            ]
        )
        original, replay = (
            json.loads(p.read_text())
            for p in (folder / (name + ".json"), scratch / (name + ".json"))
        )
        assert original["histories"] == replay["histories"]
    run(
        [
            sys.executable,
            folder / "current_control.py",
            "--geometry",
            "docs/validation/igrf_trace_audit_2026-10-13/geometry.npz",
            "--maps",
            folder / "current-q8-p3.maps.npz",
            "--output",
            scratch / "current.json",
        ]
    )
    original, replay = (
        dict(np.load(p))
        for p in (folder / "current-q8-p3.states.npz", scratch / "current.states.npz")
    )
    assert original.keys() == replay.keys()
    for key in original:
        np.testing.assert_array_equal(original[key], replay[key])
    final = json.loads((folder / "current-resolved-checks.json").read_text())
    repeated = json.loads((scratch / "current.json").read_text())
    assert final["results"] == repeated["results"]

    select = runpy.run_path(str(folder / "current_control.py"))["source_indices"]
    longitude = np.array([0.1, 0.9, 2.7])
    sources = [("closed", np.array([1.1, 1.2, 1.4]))] + [
        (r, np.array([1.7, 2.1, 2.6])) for r in ("cap", "cap", "sheet", "sheet")
    ]
    profiles = [
        np.concatenate(
            [source_profile(r, u, longitude, d, d, cap_profile="grazing") for r, u in sources],
            axis=-1,
        )
        for d in (1, 2, 3)
    ]
    for d, values in enumerate(profiles, start=1):
        raw, _ = select(d, 3)
        np.testing.assert_array_equal(profiles[-1][:, raw], values)

    edited = [
        Path("scripts/tools/check_igrf_ribbon_history.py"),
        Path("tests/test_igrf_ribbon_history.py"),
        *folder.glob("*.py"),
    ]
    run([sys.executable, "-m", "ruff", "check", *edited])
    run([sys.executable, "-m", "ruff", "format", "--check", *edited])
    run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/test_igrf_ribbon_history.py",
            "tests/test_field_line_induction.py",
            "tests/test_igrf_boundary_work.py",
            "tests/test_igrf_source_solve.py",
            "tests/test_igrf_tube_field.py",
            "tests/test_igrf_boundary_field.py",
            "--backend",
            "numpy",
            "--data-source",
            "fallback",
            "-o",
            "junit_family=legacy",
            "--junitxml=" + str(folder / "verified-numpy.xml"),
        ]
    )
    run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/test_field_line_induction.py",
            "--backend",
            "jax",
            "--data-source",
            "fallback",
            "-o",
            "junit_family=legacy",
            "--junitxml=" + str(folder / "verified-jax.xml"),
        ]
    )
    run(
        [
            sys.executable,
            "-m",
            "sphinx",
            "-q",
            "-W",
            "--keep-going",
            "-b",
            "html",
            "docs/source",
            scratch / "docs",
        ]
    )
    counts = {}
    for backend in ("numpy", "jax"):
        tree = ElementTree.parse(folder / f"verified-{backend}.xml")
        counts[backend] = {
            key: sum(int(node.get(key, 0)) for node in tree.iter("testsuite"))
            for key in ("tests", "failures", "errors", "skipped")
        }
    sources = sorted(
        set(
            [
                *edited,
                *Path("scripts/tools").glob("check_igrf_*.py"),
                *Path("src/pynamit").rglob("*.py"),
                Path("docs/source/igrf_validation.rst"),
                folder / "README.rst",
                Path("AGENTS.md"),
                Path("pyproject.toml"),
                Path("tests/conftest.py"),
                *Path("tests").glob("test_igrf_*.py"),
                Path("tests/test_field_line_induction.py"),
            ]
        )
    )
    sources = sorted({p.resolve().relative_to(Path.cwd()) for p in sources})
    with tarfile.open(folder / "sources.tar.gz", "w:gz") as archive:
        for path in sources:
            archive.add(path, arcname=path.as_posix(), recursive=False)
    report = dict(
        full_model_accepted=False,
        exact_ribbon_replay=True,
        exact_steady_state_replay=True,
        exact_nested_source_profiles=True,
        tests=counts,
        commands_successful=all(c["returncode"] == 0 for c in commands),
        python=platform.python_version(),
        versions={
            k: version(k) for k in ("numpy", "scipy", "jax", "ppigrf", "pytest", "ruff", "sphinx")
        },
        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        artifact_sha256={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.iterdir()
            if p.suffix in (".json", ".npz", ".xml")
        },
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(tests=counts, full_model_accepted=False)), flush=True)


if __name__ == "__main__":
    main()
