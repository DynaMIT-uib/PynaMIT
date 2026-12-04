"""Impose upper grazing transmission without adding states.

The added field is the regular potential forced by [E.t]=0 at the
actual IGRF grazing curve. Its amplitudes are the existing separating
sheet currents. All magnetic-energy and load cross terms are retained.
This is an experimental representation, not production acceptance.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_loaded import drive_amplitude, trajectory
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    differential_checks,
    energy_check,
    potential_field_array,
    regular_upper_potential,
)
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_sheet_geometry
from scripts.tools.check_igrf_upper_space import grazing_potential_array, upper_faraday_checks


def main():
    """Apply the lifting before, not after, evolving the system."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--loads", type=Path, required=True)
    parser.add_argument("--lift-maps", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite a previous experiment.")
    folder = Path(__file__).parent
    root = folder.parent
    geometry_path = root / "igrf_trace_audit_2026-10-13/geometry.npz"
    options_path = root / "igrf_grazing_audit_2026-10-14/loaded-n8.json"
    probe_options_path = root / "igrf_grazing_audit_2026-10-14/fresh-probes.json"
    probe_path = root / "igrf_curve_audit_2026-10-14/combined.probes.npz"
    interfaces_path = root / "igrf_grazing_audit_2026-10-14/interfaces-n8.json"
    paths = [
        Path(__file__),
        args.history,
        args.loads,
        geometry_path,
        options_path,
        probe_options_path,
        probe_path,
        interfaces_path,
        *[
            folder / (name + suffix)
            for name in ("broad-probes", "grazing-values")
            for suffix in (".json", ".npz")
        ],
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    if args.lift_maps:
        paths.append(args.lift_maps)
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    saved, upper = dict(np.load(args.history)), dict(np.load(args.loads))
    probe_options = json.loads(probe_options_path.read_text())
    broad_options = json.loads((folder / "broad-probes.json").read_text())
    limit_options = json.loads((folder / "grazing-values.json").read_text())
    probes, broad, limits = (
        dict(np.load(p))
        for p in (probe_path, folder / "broad-probes.npz", folder / "grazing-values.npz")
    )
    geometries = {}
    with np.load(geometry_path) as data:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {INNER: dict(coefficients=data[f"{region}_inner"])}
            geometries[region] = g
    geometry = tube_sheet_geometry(geometries["cap"])
    # Only potentials are new. Existing Biot--Savart source maps are
    # unchanged and remain independently evaluated from the work grid.
    requests = dict(upper=upper["points"])
    for prefix, maps in (("probe", probes), ("broad", broad), ("limit", limits)):
        for key, x in maps.items():
            if key.endswith("_points"):
                requests[prefix + "_" + key.removesuffix("_points")] = x
    lift = (
        dict(np.load(args.lift_maps))
        if args.lift_maps
        else dict(particular_transverse_jump_fraction=0.5)
    )
    if args.lift_maps and (
        "particular_transverse_jump_fraction" not in lift
        or lift["particular_transverse_jump_fraction"] != 0.5
    ):
        raise ValueError("The maps must retain the particular field's half jump.")
    for key, x in requests.items():
        if args.lift_maps:
            np.testing.assert_array_equal(lift[key + "_points"], x)
            continue
        values, errors = [], []
        for first in range(0, len(x), 64):
            value, error = grazing_potential_array(
                geometry, x[first : first + 64], longitude_degree=1
            )
            values.append(value)
            errors.append(error)
        lift[key], lift[key + "_points"] = np.concatenate(values), x
        lift[key + "_quadrature_errors"] = np.array(errors)
        np.savez_compressed(args.output.with_suffix(".maps.npz"), **lift)
        print(f"upper transmission map {key}: {len(x)} points", flush=True)

    with backend_context("numpy"):
        field = igrf_snapshot()
        basis = SHBasis(8, 8, legendre_method="scipy")
        degree = int(saved["upper_degree"]) if "upper_degree" in saved else None
        fine = SHBasis(degree, degree, legendre_method="scipy") if degree else None
        extra = (
            regular_upper_potential(upper["points"], fine, above_degree=8)[0]
            if fine
            else np.empty((len(upper["points"]), 3, 0))
        )
        B = np.concatenate(
            (
                potential_field_array(upper["points"], basis),
                extra,
                upper["footprint_potential"][:, :3],
                upper["magnetic"] @ saved["coordinates"],
            ),
            axis=-1,
        )
        count = int(saved["potential_count"])
        S = np.zeros((3, len(saved["H"])))
        S[:, count:] = saved["coordinates"][-6:-3] - saved["coordinates"][-3:]
        V, psi = lift["upper"][:, :3], lift["upper"][:, 3]
        x, w = upper["points"], upper["weights"]
        normal = x / np.linalg.norm(x, axis=-1)[:, None]
        # Green's identity covers the complete gap AND lower ball.
        cross = psi.T @ (w[:, None] * np.einsum("pc,pck->pk", normal, B))
        gram = psi.T @ (w[:, None] * np.einsum("pc,pck->pk", normal, V))
        reciprocity = gram - gram.T
        H = saved["H"] + S.T @ cross + cross.T @ S + S.T @ ((gram + gram.T) / 2) @ S
        g, E, drive = boundary_electric(field, x, B)
        new_g, new_E, _ = boundary_electric(field, x, B + V @ S)
        D = (
            saved["D"]
            + np.einsum("pci,pcj,p->ij", new_g, new_E, w, optimize=True)
            - np.einsum("pci,pcj,p->ij", g, E, w, optimize=True)
        )
        f = saved["f"] + np.einsum("pci,pc,p->i", new_g - g, drive, w, optimize=True)
        T = saved["evolution_coordinates"]
        reduced_H, reduced_D, reduced_f = T.T @ H @ T, T.T @ D @ T, T.T @ f
        eigenvalues = np.linalg.eigvalsh(reduced_H)
        evolution = np.linalg.solve(reduced_H, -np.column_stack((reduced_D, reduced_f)))
        state, rate = trajectory(
            dict(H=reduced_H, A=evolution[:, :-1], forcing=evolution[:, -1]), saved["times"]
        )
        history = {
            k: saved[k]
            for k in (
                "coordinates",
                "times",
                "potential_count",
                "normal_coefficients",
                "evolution_coordinates",
            )
        }
        history.update(
            H=H,
            D=D,
            f=f,
            state=state @ T.T,
            rate=rate @ T.T,
            reduced_A=evolution[:, :-1],
            reduced_forcing=evolution[:, -1],
            upper_grazing_lifting=S,
        )
        if degree:
            history["upper_degree"] = degree
        # Only the smooth columns of this old-degree lower trace enter
        # the direct-current checks below. It is not a projected trace
        # of the newly lifted current field; keep that scope explicit.
        history["normal_coefficients_scope"] = (
            "original smooth-potential lower trace; direct lower sheet current is used"
        )
        for prefix, maps, suffix in (
            ("probe", probes, "_currents"),
            ("broad", broad, "_magnetic"),
            ("limit", limits, "_magnetic"),
        ):
            for key in list(maps):
                if key.endswith(suffix):
                    added = lift[prefix + "_" + key.removesuffix(suffix)][:, :3]
                    maps[key] = maps[key].copy()
                    maps[key][..., -6:-3] += added
                    maps[key][..., -3:] -= added
        checks, _ = differential_checks(
            field,
            geometries,
            history,
            normal_degree=8,
            trace_degree=8,
            radial_degree=1,
            longitude_degree=1,
            order=probe_options["source_order"],
            step=probe_options["difference_step"],
            probe_fields=probes,
            lower_current_method="direct",
            footprint_potentials=True,
            transmission_lifting=True,
            grazing_lifting=True,
            upper_degree=degree,
        )
        upper_checks = upper_faraday_checks(
            field, history, broad, broad_options, normal_degree=8, upper_degree=degree
        )
        limit_checks = []
        for item in limit_options["checks"]:
            key = item["probe_key"]
            x = limits[key + "_points"][:1]
            extra = (
                regular_upper_potential(x, fine, above_degree=8)[0]
                if fine
                else np.empty((1, 3, 0))
            )
            B = np.concatenate(
                (
                    potential_field_array(x, basis),
                    extra,
                    limits[key + "_footprint_potential"][:1, :3],
                    limits[key + "_magnetic"][:1] @ history["coordinates"],
                ),
                axis=-1,
            )
            _, E, drive = boundary_electric(field, x, B)
            electric = E[0] @ history["state"].T + drive[0, :, None] * drive_amplitude(
                history["times"]
            )
            _, jac = tube_jacobian(geometries["cap"], np.array([[0, item["labels"][1], 0]]))
            tangent = jac[0, 1, 0] / np.linalg.norm(jac[0, 1, 0])
            limit_checks.append(dict(item, curve_tangent_electric=(tangent @ electric).tolist()))
        contours = []
        for item in json.loads(interfaces_path.read_text())["checks"]:
            circulation, enclosed = (
                np.array(item["circulation_operator"]),
                np.array(item["enclosed_current_operator"]),
            )
            entry = {}
            for name in ("state", "rate"):
                current = history[name][:, count:]
                defect = current @ (circulation - enclosed)
                entry[name] = dict(
                    defect=defect.tolist(),
                    relative_to_peak=float(np.max(abs(defect)) / np.max(abs(current @ enclosed))),
                )
            contours.append(entry)
    np.savez_compressed(args.output.with_suffix(".npz"), **history)
    np.savez_compressed(
        args.output.with_suffix(".checks.npz"),
        **{
            prefix + "_" + k: v
            for prefix, maps in (("probe", probes), ("broad", broad), ("limit", limits))
            for k, v in maps.items()
        },
    )
    report = dict(
        full_model_accepted=False,
        control={k: str(v) for k, v in vars(args).items()},
        minimum_energy_eigenvalue=float(eigenvalues[0]),
        evolved_size=T.shape[1],
        potential_gram=gram.tolist(),
        potential_energy_reciprocity=reciprocity.tolist(),
        energy=energy_check(history, history["state"], history["rate"], history["times"]),
        checks=checks,
        upper_checks=upper_checks,
        grazing_limits=limit_checks,
        current_contours=contours,
        scope="Physical upper transmission lifting tied to existing sheet currents; full energy cross terms, unchanged lower sheet current. Old energy uncertainty remains; no full electric reconstruction acceptance.",
        provenance=provenance,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                size=T.shape[1],
                minimum_energy_eigenvalue=eigenvalues[0],
                boundary_maxima=[
                    max(abs(np.array(c["faraday_defect"])))
                    for c in checks
                    if c["domain"] != "volume"
                ],
                broad_upper_maximum=max(
                    max(abs(np.array(c["faraday_defect"]))) for c in upper_checks
                ),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
