"""Check polar source interpolation against unused direct Green maps.

Use every state and ODE rate of the supplied history, without fitting
either. Compare the two independent prepared work grids in both
directions. Also compare the four upper electric-curl probes using
their direct source integrals. Interpolation error, Green integration
error and the total solution's Faraday defect remain different checks.
"""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_work import interpolate_upper_sources
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric
from scripts.tools.check_igrf_tube_field import tube_jacobian


def main():
    """Measure interpolation errors on the same evolved sources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed experiment.")
    root = Path(__file__).parent
    previous = root.parent / "igrf_work_resolution_audit_2026-10-14"
    maps_path = previous / "matched-mu16-lower12.maps.npz"
    fine_path = root / "upper-q24-budget.npz"
    probe_path = previous / "boundary-probes.maps.npz"
    geometry_path = root.parent / "igrf_trace_audit_2026-10-13/geometry.npz"
    point_driver = root.parent / "igrf_upper_residual_audit_2026-10-14/audit.py"
    point_interpolation = runpy.run_path(str(point_driver))["interpolate_sources"]
    with np.load(maps_path) as data:
        coarse = {k.removeprefix("upper_"): data[k] for k in data.files if k.startswith("upper_")}
    fine, h = dict(np.load(fine_path)), dict(np.load(args.history))
    with np.load(geometry_path) as data:
        geometry = dict(
            region="cap",
            **{k: data[f"cap_{k}"] for k in ("coefficients", "derivatives", "orders")},
        )
    with np.load(probe_path) as data:
        prefix = "cap_0_0_0.0002_"
        original = {k.removeprefix(prefix): data[k] for k in data.files if k.startswith(prefix)}
    probes = [(0, original)]
    paths = [
        Path(__file__),
        args.history,
        maps_path,
        fine_path,
        probe_path,
        geometry_path,
        point_driver,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    for leg, name in (
        (0, "igrf-upper-direct-0-0.015.npz"),
        (1, "igrf-upper-direct-1-0.08.npz"),
        (0, "igrf-upper-direct-0-0.8.npz"),
    ):
        paths.append(root / name)
        probes.append((leg, dict(np.load(root / name))))
    field = igrf_snapshot()
    start = int(h["upper_interface_start"]) + h["upper_interface_coefficients"].shape[1]
    count = h["coordinates"].shape[1]
    rows, curl_rows = [], []
    for quantity in ("state", "rate"):
        amplitudes = np.concatenate(
            (h[quantity][:, start:-count].T, h["coordinates"] @ h[quantity][:, -count:].T)
        )
        for source, target, q, nv, qt, nt in (
            (coarse, fine, 16, 48, 24, 64),
            (fine, coarse, 24, 64, 16, 48),
        ):
            raw = np.concatenate(
                (source["footprint_potential"][:, :3], source["magnetic"]), axis=-1
            )
            values = (raw @ amplitudes).reshape(2, q, nv, 3, -1)
            target_mu = np.sin(target["labels"][: qt * nt : nt, 0])
            interpolated = interpolate_upper_sources(values, target_mu, nt).reshape(
                -1, 3, len(h["times"])
            )
            exact = (
                np.concatenate((target["footprint_potential"][:, :3], target["magnetic"]), axis=-1)
                @ amplitudes
            )
            g, E, _ = boundary_electric(field, target["points"], exact)
            gi, Ei, _ = boundary_electric(field, target["points"], interpolated)
            plain = point_interpolation(
                values.reshape(2, q, nv, -1), target["labels"], target["leg"]
            ).reshape(-1, 3, len(h["times"]))
            _, Eplain, _ = boundary_electric(field, target["points"], plain)
            keep = slice(1, None) if quantity == "rate" else slice(None)
            squared = [
                np.einsum("pct,pct,p->", x[..., keep], x[..., keep], target["weights"])
                for x in (gi - g, g, Ei - E, E, Eplain - E)
            ]
            rows.append(
                dict(
                    quantity=quantity,
                    source_order=q,
                    target_order=qt,
                    load_relative_norm=float(np.sqrt(squared[0] / squared[1])),
                    electric_relative_norm=float(np.sqrt(squared[2] / squared[3])),
                    plain_electric_relative_norm=float(np.sqrt(squared[4] / squared[3])),
                )
            )
            mu = (roots_legendre(q)[0] + 1) / 2
            turned = np.roll(values, nv // 2, axis=2)
            even = ((values + turned) / 2).reshape(2, q, nv, -1)
            odd = (
                (values - turned) / (2 * np.sqrt(1 - mu**2)[None, :, None, None, None])
            ).reshape(2, q, nv, -1)
            for leg, probe in probes:
                labels = probe["labels"]
                legs = np.full(len(labels), leg)
                part = point_interpolation(even, labels, legs)
                part += np.cos(labels[:, :1]) * point_interpolation(odd, labels, legs)
                part = part.reshape(-1, 3, len(h["times"]))
                magnetic = probe["magnetic"].copy()
                width = probe["upper_potential"].shape[-1]
                magnetic[..., -2 * width : -width] += probe["upper_potential"][:, :3]
                magnetic[..., -width:] -= probe["upper_potential"][:, :3]
                exact = np.concatenate((probe["footprint"][:, :3], magnetic), axis=-1) @ amplitudes
                _, actual, _ = boundary_electric(field, probe["points"], exact)
                _, estimated, _ = boundary_electric(field, probe["points"], part)
                error = estimated - actual
                step = labels[0, 0] - labels[2, 0]
                _, jac = tube_jacobian(geometry, labels[:1])
                ja, jv = jac[0, :2, leg]
                n = probe["points"][0] / np.linalg.norm(probe["points"][0])
                derivative = np.einsum(
                    "s,asct->act", [1, -8, 8, -1], error[1:].reshape(2, 4, 3, -1)
                ) / (12 * step)
                curl_error = (jv @ derivative[0] - ja @ derivative[1]) / (n @ np.cross(ja, jv))
                curl_rows.append(
                    dict(
                        quantity=quantity,
                        source_order=q,
                        leg=leg,
                        labels=labels[0].tolist(),
                        electric_error=error[0].tolist(),
                        electric_curl_error=curl_error.tolist(),
                    )
                )
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        source_grid_checks=rows,
        direct_probe_checks=curl_rows,
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for row in rows:
        print(row, flush=True)


if __name__ == "__main__":
    main()
