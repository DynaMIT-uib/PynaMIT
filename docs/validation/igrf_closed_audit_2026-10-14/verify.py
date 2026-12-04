"""Verify nested maps, probe uncertainty and exact numerical replay."""

import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
from importlib.metadata import version
from pathlib import Path
from xml.etree import ElementTree

import numpy as np


def main():
    """Separate software verification from physical acceptance."""
    folder = Path(__file__).parent
    output = folder / "verification.json"
    if output.exists():
        raise FileExistsError(output)
    scratch = Path(tempfile.mkdtemp(prefix="igrf-closed-replay-"))
    env = dict(
        os.environ,
        PYTHONPATH=".:src:../kompe/src",
        VECLIB_MAXIMUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MPLCONFIGDIR="/private/tmp/pynamit-validation-mpl",
    )
    command = [
        sys.executable,
        "docs/validation/igrf_ribbon_audit_2026-10-14/current_control.py",
        "--geometry",
        "docs/validation/igrf_trace_audit_2026-10-13/geometry.npz",
        "--maximum",
        "3",
        "--maximum-longitude",
        "8",
        "--longitude-orders",
        "3",
        "4",
        "6",
        "8",
        "--maps",
        str(folder / "complete-longitude-q8.maps.npz"),
        "--output",
        str(scratch / "replay.json"),
    ]
    result = subprocess.run(
        command, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    (folder / "replay-command.json").write_text(
        json.dumps(
            dict(command=command, returncode=result.returncode, output=result.stdout), indent=2
        )
        + "\n"
    )
    if result.returncode:
        raise RuntimeError(result.stdout)
    a, b = (
        dict(np.load(p))
        for p in (folder / "complete-longitude-q8.states.npz", scratch / "replay.states.npz")
    )
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    original, replay = (
        json.loads(p.read_text())
        for p in (folder / "complete-longitude-q8.json", scratch / "replay.json")
    )
    assert original["results"] == replay["results"]

    # Compare electric arrays before compressing them to one norm.
    coarse, fine = (
        dict(np.load(folder / (name + ".fields.npz"))) for name in ("offgrid-q6", "offgrid-q6-s24")
    )
    for k in ("points", "labels", "weights", "region", "leg"):
        np.testing.assert_array_equal(coarse[k], fine[k])
    uncertainty = {}

    def norm(e):
        return np.sqrt(np.einsum("pc,pc,p->", e, e, fine["weights"]))

    for m in (3, 4, 6, 8):
        key = f"electric_m{m}"
        difference = coarse[key] - fine[key]
        uncertainty[m] = dict(
            relative_electric_area_change=float(norm(difference) / norm(fine[key])),
            maximum_absolute_vector_change=float(np.max(np.linalg.norm(difference, axis=-1))),
        )
    baseline = dict(np.load("docs/validation/igrf_ribbon_audit_2026-10-14/current-q8-p3.maps.npz"))
    enriched = dict(np.load(folder / "longitude-q8.maps.npz"))
    indices = np.concatenate([p * 17 + np.arange(7) for p in range(4)])
    for key in ("inner", "upper", "cap_start", "cap_end", "closed_start", "closed_end"):
        suffix = "_magnetic" if key in ("upper", "cap_start") else "_sheet_current"
        np.testing.assert_array_equal(
            enriched[key][..., indices], baseline[key + suffix][..., :28]
        )

    # Some controls preceded later diagnostic-only edits. Recover their
    # exact sources by content hash, not by silently using today's file.
    archives = [
        Path("docs/validation/igrf_ribbon_audit_2026-10-14/sources.tar.gz"),
        *folder.glob("*-sources.tar.gz"),
    ]
    archived = {}
    for archive in archives:
        with tarfile.open(archive) as tf:
            for member in tf:
                if member.isfile() and member.name.endswith(".py"):
                    content = tf.extractfile(member).read()
                    archived[hashlib.sha256(content).hexdigest()] = content
    reports = [
        folder / (name + ".json")
        for name in (
            "longitude-q8",
            "longitude-lower12",
            "radial6-q8",
            "complete-longitude-q8",
            "complete-lower12",
            "closed-work-q10-lower12",
            "matched-radial6",
            "matched-radial6-lower12",
            "offgrid-q6",
            "offgrid-q6-s24",
            "offgrid-q10",
        )
    ]
    with tarfile.open(folder / "verified-sources.tar.gz", "w:gz") as tf:
        for path in reports:
            report = json.loads(path.read_text())
            for name, expected in report["provenance"].items():
                if not name.endswith(".py"):
                    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
                    continue
                content = Path(name).read_bytes()
                if hashlib.sha256(content).hexdigest() != expected:
                    content = archived[expected]
                assert hashlib.sha256(content).hexdigest() == expected
                entry = tarfile.TarInfo(path.stem + "/" + name)
                entry.size = len(content)
                tf.addfile(entry, io.BytesIO(content))
    tests = {}
    for filename in ("verified-numpy.xml", "jax-tests.xml"):
        suites = list(ElementTree.parse(folder / filename).getroot())
        tests[filename] = {
            k: sum(int(s.attrib[k]) for s in suites)
            for k in ("tests", "failures", "errors", "skipped")
        }
        assert (
            tests[filename]["failures"]
            == tests[filename]["errors"]
            == tests[filename]["skipped"]
            == 0
        )
    report = dict(
        exact_state_replay=True,
        exact_report_replay=True,
        exact_old_source_columns=True,
        quadrature_uncertainty=uncertainty,
        area_probe_refinement={
            name: [
                r["checks"][0]["relative_area_norm"]
                for r in json.loads((folder / (name + ".json")).read_text())["results"]
            ]
            for name in ("offgrid-q6", "offgrid-q10")
        },
        tests=tests,
        full_model_accepted=False,
        runtime=dict(
            python=platform.python_version(),
            **{
                p: version(p)
                for p in ("numpy", "scipy", "jax", "ppigrf", "pytest", "ruff", "sphinx")
            },
        ),
        kompe_sources={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path("../kompe/src/kompe").rglob("*.py")
        },
        artifact_hashes={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.iterdir()
            if p.is_file()
        },
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(tests=tests, quadrature_uncertainty=uncertainty)), flush=True)


if __name__ == "__main__":
    main()
