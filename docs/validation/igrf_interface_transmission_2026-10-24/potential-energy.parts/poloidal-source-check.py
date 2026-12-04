"""Independent source/interpolation checks for sensitive current fields.

Check the unchanged trial, not a new trajectory. Contract the regular
and log reference fields and three explicit current coordinates before
integrating. This is not a bound on every trial direction.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from numpy.polynomial.chebyshev import chebval
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_spectral_energy import shell_current_moments
from scripts.tools.check_igrf_tube_field import load_tube_geometry

directory = Path(__file__).parents[1]
output = directory / "poloidal-source-check-l64.json"
if output.exists():
    raise FileExistsError(output)
reference = directory / "unrestricted-potential-reference.npz"
geometry_path = directory / "shared-geometry-control.npz"
with np.load(reference) as h:
    amplitudes = np.zeros((994, 5))
    amplitudes[:945, 0] = h["reference_state"][-994:-49]
    amplitudes[945:, 1] = h["reference_state"][-49:]
    amplitudes[[454, 493, 993], [2, 3, 4]] = 1
basis = SHBasis(64, 64, legendre_method="scipy")
ell = np.asarray(basis.n)
coefficients = np.zeros((20, 3, len(ell), 5))
regular = logarithmic = physical_inputs = None
paths = [Path(__file__), reference, geometry_path]
for name in (
    "volume-full-l8-r20-q48-n192",
    "volume-full-l9-16-r20-q48-n192",
    "volume-full-l17-32-r20-q48-n192",
    "volume-full-l33-64-r20-q48-n192",
):
    path = directory / (name + ".npz")
    report_path = path.with_suffix(".json")
    report = json.loads(report_path.read_text())
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == report["sha256"]
    inputs = tuple(report["provenance"][report["options"][key]] for key in ("reference", "geometry"))
    assert physical_inputs is None or inputs == physical_inputs
    physical_inputs = inputs
    with np.load(path) as source:
        rows = (ell >= int(source["min_degree"])) & (ell <= int(source["degree"]))
        coefficients[:, :, rows] = source["coefficients"] @ amplitudes
        raw = source["coordinates"] @ amplitudes
        log = source["closed_log_coordinates"] @ amplitudes
        assert regular is None or np.array_equal(regular, raw)
        assert logarithmic is None or np.array_equal(logarithmic, log)
        regular, logarithmic = raw, log
    paths.extend((path, report_path))
for path, expected in zip((reference, geometry_path), physical_inputs, strict=True):
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
geometry = load_tube_geometry(geometry_path)
rows = []
for radius in (1.1, 1.25, 1.49):
    t = np.sqrt(OUTER - radius)
    interpolated = chebval(2 * t / np.sqrt(OUTER - INNER) - 1, coefficients)
    interpolated /= np.array([1, t, t])[:, None, None]
    moments = []
    for order in (48, 64):
        moments.append(
            shell_current_moments(
                geometry,
                basis,
                radius,
                radial_degree=24,
                longitude_degree=20,
                coordinates=regular,
                closed_log_coordinates=logarithmic,
                order=order,
                longitudes=192,
            )
        )
        print("Source check", radius, order, flush=True)
    scale = np.linalg.norm(moments[-1], axis=1)
    rows.append(
        dict(
            radius=radius,
            relative_interpolation_change=np.divide(
                np.linalg.norm(interpolated - moments[0], axis=1), scale
            ).tolist(),
            relative_source_order_change=np.divide(
                np.linalg.norm(moments[1] - moments[0], axis=1), scale
            ).tolist(),
        )
    )
paths += list(Path("scripts/tools").glob("check_igrf_*.py"))
provenance = {}
for path in paths:
    with path.open("rb") as stream:
        provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
output.write_text(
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
            rows=rows,
            provenance=provenance,
        ),
        indent=2,
    )
    + "\n"
)
