"""Compare longitude quadrature costs on fixed IGRF current probes.

Only source longitude is refined. The physical geometry and saved
current rates are unchanged. A deliberately small, fixed angle rule
isolates this integral; it does not certify the complete volume form.
Each identity-weighted target probes the bounded Poisson flux kernel,
not a pointwise magnetic field or a complete scalar surface integral.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_tube_field import tube_jacobian
from steady_check import read_steady
from volume_current_pairing import volume_flux_pairing
from volume_sources import saved_current_coordinates


def main():
    """Time far/near integrals and retain every probe result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve benchmark evidence; use a fresh output.")
    report = json.loads(args.history.with_suffix(".json").read_text())
    with args.history.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != report["sha256"]:
        parser.error("Changed trajectory.")
    reference = Path(report["options"]["reference"])
    h, geometry, parent = read_steady(reference)
    if (
        parent["sha256"] != report["reference_sha256"]
        or parent["provenance"][parent["geometry"]] != report["geometry_sha256"]
    ):
        parser.error("Trajectory, physical trial and geometry must agree.")
    regular, logarithmic = saved_current_coordinates(h)
    with np.load(args.history) as saved:
        # Skip the nearly zero equilibrium rate, not any current mode.
        times = saved["times"][1:]
        rates = saved["rate"][1:, -regular.shape[1] :].T
    regular = regular @ rates
    logarithmic = None if logarithmic is None else logarithmic @ rates
    provenance = {}
    for path in (
        args.history,
        args.history.with_suffix(".json"),
        reference,
        reference.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path(__file__).with_name("volume_current_pairing.py"),
        Path(__file__).with_name("potential_current_energy.py"),
        Path(__file__).with_name("volume_sources.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
        Path("scripts/tools/check_igrf_boundary_field.py"),
    ):
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    order = 4
    angle_nodes = (roots_legendre(order)[0] + 1) / 2
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        history_sha256=report["sha256"],
        times=times.tolist(),
        source_angle_order=order,
        cases=[],
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
        native_threads={
            name: os.environ.get(name)
            for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
        },
    )
    for region in ("cap", "closed"):
        s = angle_nodes[1]
        angle = np.pi / 2 * (s * (2 - s) if region == "closed" else s)
        longitude = np.arange(8) * (2 * np.pi / 8)
        labels = np.column_stack((np.full(8, angle), longitude, np.ones(8)))
        points = tube_jacobian(geometry[region], labels)[0].reshape(-1, 3)
        charges = np.eye(len(points))
        for fraction in (0.5, 0.9993855036262131):
            case = dict(region=region, fraction=fraction, target_labels=labels.tolist(), rules=[])
            for rule in (
                dict(source_longitudes=128),
                dict(source_longitudes=512),
                dict(source_longitudes=2048),
                dict(rtol=1e-8),
                dict(rtol=1e-10),
            ):
                started = perf_counter()
                value, info = volume_flux_pairing(
                    geometry[region],
                    points,
                    charges,
                    np.repeat(longitude, 2),
                    regular,
                    logarithmic,
                    degree=int(h["current_degree"]),
                    longitude_degree=int(h["current_longitude_degree"]),
                    fraction=fraction,
                    order=order,
                    radius=INNER,
                    **rule,
                )
                case["rules"].append(
                    dict(
                        requested=rule,
                        info=info,
                        seconds=perf_counter() - started,
                        pairing=value.tolist(),
                    )
                )
                print(region, fraction, rule, case["rules"][-1]["seconds"], flush=True)
            comparator = np.asarray(case["rules"][-1]["pairing"])
            for rule in case["rules"]:
                difference = np.asarray(rule["pairing"]) - comparator
                rule["relative_max_norm_difference"] = float(
                    np.max(abs(difference)) / np.max(abs(comparator))
                )
                rule["maximum_absolute_difference"] = float(np.max(abs(difference)))
            result["cases"].append(case)
            result["complete"] = len(result["cases"]) == 4
            pending = args.output.with_suffix(".pending.json")
            pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            pending.replace(args.output)


if __name__ == "__main__":
    main()
