"""Resolve the high-harmonic radial interpolation on five fixed fields.

Use exact saved currents, no new physical modes. Independent direct
moments check interpolants of 20, 40 and 60 nodes. The 60-node Gauss
Chebyshev rule contains the old 20 nodes, whose values are reused.
This contraction tests a suspected representation error efficiently;
it is not an all-current energy matrix or a new trajectory.
"""

import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from numpy.polynomial.chebyshev import chebval
from scipy.fft import dct
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_spectral_energy import shell_current_moments
from scripts.tools.check_igrf_tube_field import load_tube_geometry

directory = Path(__file__).parents[1]
audit = directory.parent / "igrf_interface_potential_audit_2026-10-14"
sys.path.insert(0, str(audit))
from trace_energy import poloidal_current_energy  # noqa: E402

output = directory / "poloidal-radial-refinement.npz"
if output.exists() or output.with_suffix(".json").exists():
    raise FileExistsError(output)
reference = directory / "unrestricted-potential-reference.npz"
geometry_path = directory / "shared-geometry-control.npz"
source_path = directory / "volume-full-l33-64-r20-q48-n192.npz"
report = json.loads(source_path.with_suffix(".json").read_text())
for path, digest in (
    (source_path, report["sha256"]),
    (reference, report["provenance"][report["options"]["reference"]]),
    (geometry_path, report["provenance"][report["options"]["geometry"]]),
):
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == digest
with np.load(reference) as h:
    amplitudes = np.zeros((994, 5))
    amplitudes[:945, 0] = h["reference_state"][-994:-49]
    amplitudes[945:, 1] = h["reference_state"][-49:]
    amplitudes[[454, 493, 993], [2, 3, 4]] = 1
with np.load(source_path) as source:
    coefficients = {20: source["coefficients"] @ amplitudes}
    regular = source["coordinates"] @ amplitudes
    logarithmic = source["closed_log_coordinates"] @ amplitudes
geometry = load_tube_geometry(geometry_path)
basis = SHBasis(64, 64, min_degree=33, legendre_method="scipy")
started = perf_counter()
for count in (40, 60):
    nodes = np.cos(np.pi * (np.arange(count) + 0.5) / count)
    samples = []
    for i, node in enumerate(nodes):
        t = (node + 1) * np.sqrt(OUTER - INNER) / 2
        if count == 60 and i % 3 == 1:
            moments = chebval(node, coefficients[20])
        else:
            moments = shell_current_moments(
                geometry,
                basis,
                OUTER - t**2,
                radial_degree=24,
                longitude_degree=20,
                coordinates=regular,
                closed_log_coordinates=logarithmic,
                order=48,
                longitudes=192,
            )
            moments *= np.array([1, t, t])[:, None, None]
        samples.append(moments)
        if (i + 1) % 10 == 0:
            print(
                "Radial interpolation",
                count,
                i + 1,
                "seconds",
                round(perf_counter() - started, 1),
                flush=True,
            )
    coefficients[count] = dct(np.asarray(samples), type=2, axis=0) / count
    coefficients[count][0] /= 2
    np.savez_compressed(
        output.with_name(f"poloidal-radial-r{count}.npz"),
        coefficients=coefficients[count],
        current_amplitudes=amplitudes,
    )
rows, saved = [], dict(current_amplitudes=amplitudes)
for count, values in coefficients.items():
    currents = dict(
        basis=basis, coefficients=values, source="independent-segments", current_field="free"
    )
    gram, boundary = poloidal_current_energy(currents, radial_order=48, green_order=80)
    saved[f"gram_{count}"] = gram
    saved[f"boundary_{count}"] = boundary
for radius in (1.1, 1.25, 1.49):
    t = np.sqrt(OUTER - radius)
    direct = shell_current_moments(
        geometry,
        basis,
        radius,
        radial_degree=24,
        longitude_degree=20,
        coordinates=regular,
        closed_log_coordinates=logarithmic,
        order=64,
        longitudes=192,
    )
    scale = np.linalg.norm(direct, axis=1)
    errors = {}
    for count, values in coefficients.items():
        moment = chebval(2 * t / np.sqrt(OUTER - INNER) - 1, values)
        moment /= np.array([1, t, t])[:, None, None]
        errors[count] = (np.linalg.norm(moment - direct, axis=1) / scale).tolist()
    rows.append(dict(radius=radius, relative_errors=errors))
np.savez_compressed(output, **saved)
paths = [
    Path(__file__),
    reference,
    geometry_path,
    source_path,
    source_path.with_suffix(".json"),
    audit / "trace_energy.py",
]
paths += list(Path("scripts/tools").glob("check_igrf_*.py"))
provenance = {}
for path in paths:
    with path.open("rb") as stream:
        provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
with output.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
output.with_suffix(".json").write_text(
    json.dumps(
        dict(
            scope=__doc__,
            full_model_accepted=False,
            dynamic_solve=False,
            fields=[
                "regular reference",
                "log reference",
                "current 454",
                "current 493",
                "current 993",
            ],
            components=["radial", "cf", "df"],
            degree_band=[33, 64],
            rows=rows,
            provenance=provenance,
            sha256=digest,
            elapsed_seconds=perf_counter() - started,
        ),
        indent=2,
    )
    + "\n"
)
print("Completed radial interpolation control", perf_counter() - started, flush=True)
