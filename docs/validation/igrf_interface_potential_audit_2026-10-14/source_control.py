"""Refine independent source fields at the failing near-grazing probe.

Hold the solved state and potential fixed. Resolve the volume current
and lower-footprint potential separately from the already adaptive sheet
integral. Report their changes in both the field and surface Faraday;
small field differences alone are not derivative-error certification.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_curve_quadrature import curve_current_array
from scripts.tools.check_igrf_interface_potential import interface_potential_traces
from scripts.tools.check_igrf_loaded import drive_amplitude
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_ribbon_history import history_fields
from scripts.tools.check_igrf_source_solve import boundary_electric, lower_potential_array
from scripts.tools.check_igrf_tube_field import tube_jacobian


def main():
    """Refine source integrals with all solved amplitudes unchanged."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", type=int, nargs="+", default=[32, 48])
    parser.add_argument(
        "--work-nodes",
        action="store_true",
        help="Refine representative direct work sources instead of the curl probe",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed experiment.")
    root = Path(__file__).parent
    history_path = root / "fine-work-p10-l48.npz"
    reference_path = root.parent / "igrf_work_resolution_audit_2026-10-14/dynamic-fine-l48.npz"
    maps_path = root / "igrf-upper-direct-0-0.015.npz"
    geometry_path = root.parent / "igrf_trace_audit_2026-10-13/geometry.npz"
    history, reference, original = (
        dict(np.load(p)) for p in (history_path, reference_path, maps_path)
    )
    geometry = {}
    with np.load(geometry_path) as data:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                r: dict(
                    radius=r,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_{name}"],
                )
                for r, name in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometry[region] = g
    field = igrf_snapshot()
    basis = SHBasis(12, 12, legendre_method="scipy")
    if args.work_nodes:
        work_path = root / "upper-q24-budget.npz"
        with np.load(work_path) as data:
            indices = np.r_[
                np.array([0, 1, 2, 4, 8, 16, 23]) * 64 + 7,
                24 * 64 + np.array([0, 1, 2, 4, 8, 16, 23]) * 64 + 7,
            ]
            work = {
                k: data[k][indices]
                for k in ("points", "labels", "region", "magnetic", "footprint_potential")
            }
        samples = {k: work[k] for k in ("points", "labels", "region")}
        old_states = history["reference_embedding"] @ history["state"].T
        Q = reference["coordinates"]
        raw = Q @ old_states[-Q.shape[1] :]
        smooth_count = (
            basis.coefficient_count + SHBasis(16, 16, legendre_method="scipy").coefficient_count
        )
        footprint_amplitudes = old_states[smooth_count : -Q.shape[1]]
        values = []
        for order in [16, *args.orders]:
            if order == 16:
                volume, footprint = work["magnetic"][..., :300], work["footprint_potential"]
            else:
                volume = curve_current_array(
                    geometry,
                    samples,
                    order=order,
                    segments=512,
                    radial_degree=3,
                    longitude_degree=12,
                )
                footprint, _ = lower_potential_array(
                    field,
                    geometry,
                    samples,
                    order=order,
                    radial_degree=3,
                    longitude_degree=12,
                    transmission_lifting=True,
                    grazing_lifting=True,
                )
            magnetic = volume @ raw[:300] + footprint[:, :3] @ footprint_amplitudes
            _, electric, _ = boundary_electric(field, samples["points"], magnetic)
            values.append(electric)
            print(
                "Work source order",
                order,
                "max electric change",
                float(np.max(abs(electric - values[0]))),
                flush=True,
            )
        paths = [
            Path(__file__),
            history_path,
            reference_path,
            work_path,
            geometry_path,
            *Path("scripts/tools").glob("check_igrf_*.py"),
        ]
        np.savez_compressed(args.output.with_suffix(".npz"), **samples, electric=np.stack(values))
        args.output.write_text(
            json.dumps(
                dict(
                    scope="Direct source refinement on selected upper work nodes; state and all potential amplitudes frozen.",
                    full_model_accepted=False,
                    orders=[16, *args.orders],
                    labels=samples["labels"].tolist(),
                    electric_changes=[(value - values[0]).tolist() for value in values[1:]],
                    provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                ),
                indent=2,
            )
            + "\n"
        )
        return
    samples = {k: original[k] for k in ("points", "labels", "region")}
    _, jac = tube_jacobian(geometry["cap"], samples["labels"])
    jac = jac[:, :, 0]
    normal = samples["points"][0] / OUTER
    step = samples["labels"][0, 0] - samples["labels"][2, 0]
    gradient = interface_potential_traces(
        samples["labels"], np.zeros(len(jac), int), jac, radial_degree=10, longitude_degree=12
    )[1]
    start = int(history["upper_interface_start"])
    regional = slice(start, start + gradient.shape[-1])
    results = []
    for order in [24, *args.orders]:
        source = dict(original)
        if order != 24:
            volume = curve_current_array(
                geometry, samples, order=order, segments=512, radial_degree=3, longitude_degree=12
            )
            source["magnetic"] = np.concatenate((volume, original["magnetic"][..., 300:]), axis=-1)
            source["footprint"], _ = lower_potential_array(
                field,
                geometry,
                samples,
                order=order,
                radial_degree=3,
                longitude_degree=12,
                transmission_lifting=True,
                grazing_lifting=True,
            )
            np.savez_compressed(
                args.output.with_name(args.output.stem + f"-q{order}.npz"), **source
            )
        old_B, _ = history_fields(reference, source, basis)
        B = old_B @ history["reference_embedding"]
        B[..., regional] = gradient
        _, E, drive = boundary_electric(field, samples["points"], B)
        electric = E @ history["state"].T + drive[..., None] * drive_amplitude(history["times"])
        derivative = np.einsum(
            "s,asct->act", [1, -8, 8, -1], electric[1:].reshape(2, 4, 3, -1)
        ) / (12 * step)
        curl = (jac[0, 1] @ derivative[0] - jac[0, 0] @ derivative[1]) / (
            normal @ np.cross(jac[0, 0], jac[0, 1])
        )
        row = dict(order=order, segments=256 if order == 24 else 512, electric_curl=curl.tolist())
        if results:
            row["steady_curl_relative_change"] = float(
                abs(curl[0] - results[0]["electric_curl"][0]) / abs(results[0]["electric_curl"][0])
            )
        results.append(row)
        print(row, flush=True)
        paths = [
            Path(__file__),
            history_path,
            reference_path,
            maps_path,
            geometry_path,
            *Path("scripts/tools").glob("check_igrf_*.py"),
        ]
        args.output.write_text(
            json.dumps(
                dict(
                    full_model_accepted=False,
                    scope=__doc__,
                    results=results,
                    provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                ),
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
