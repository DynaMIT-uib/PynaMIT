"""Independent boundary Faraday checks on coupled histories.

Spatial differences act on the boundary electric law, never on time.
The magnetic rate is the complete saved ODE rate. Compare harmonic
continuations at several degrees on exactly the same state and rate.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.check_igrf_boundary_work import upper_boundary_source_field
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import (
    enriched_potential_traces,
    harmonic_potential_field,
    interface_potential_traces,
    lower_boundary_potential_field,
    lower_interface_traces,
)
from scripts.tools.check_igrf_loaded import drive_amplitude
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_ribbon_history import history_fields
from scripts.tools.check_igrf_source_solve import boundary_electric, spherical_arrays
from scripts.tools.check_igrf_spectral_energy import energy_modes
from scripts.tools.check_igrf_tube_field import tube_jacobian


def main():
    """Check direct probes without fitting either Faraday side."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--upper-probe", nargs=2, action="append", default=[], metavar=("LEG", "MAP")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--modal-control",
        action="store_true",
        help="Also report the energy-cutoff magnetic rate; never substitute it for the direct-field acceptance check.",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed experiment.")
    root = Path("docs/validation/igrf_work_resolution_audit_2026-10-14")
    reference_path = root / "dynamic-fine-l48.npz"
    maps_path = root / "boundary-probes.maps.npz"
    geometry_path = Path("docs/validation/igrf_trace_audit_2026-10-13/geometry.npz")
    reference, maps = dict(np.load(reference_path)), dict(np.load(maps_path))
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
    field, basis = igrf_snapshot(), SHBasis(12, 12, legendre_method="scipy")
    rows = []
    energy_path = root / "energy-fine-l48.sources.npz"
    energy = dict(np.load(energy_path)) if args.modal_control else None
    for path in args.history:
        history = dict(np.load(path))
        C = history["upper_interface_coefficients"]
        full_basis = SHBasis(
            int(history["upper_interface_degree"]),
            int(history["upper_interface_degree"]),
            legendre_method="scipy",
        )
        start = int(history["upper_interface_start"])
        regional = slice(start, start + C.shape[1])
        adapted = "boundary_correction_coefficients" in history
        normal_modes = None
        if args.modal_control:
            cutoff = int(history["energy_degree"])
            modal_basis = SHBasis(cutoff, cutoff, legendre_method="scipy")
            ell = np.asarray(modal_basis.n)
            selected = np.asarray(SHBasis(48, 48, legendre_method="scipy").n) <= cutoff
            current = dict(
                basis=modal_basis,
                source="independent-segments",
                current_field="free",
                coefficients=energy["coefficients"][:, :, selected],
                current_coordinates=history["coordinates"],
            )
            normal_modes = (
                energy_modes(
                    current,
                    12,
                    INNER,
                    energy["lower_moments"][selected],
                    energy["upper_moments"][selected],
                    upper_degree=16,
                )[0]
                @ history["reference_embedding"]
            )
            regular = ell / INNER * (INNER / OUTER) ** ell
            normal_modes[:, regional] = regular[:, None] * C[np.asarray(full_basis.n) <= cutoff]
            normal_modes += regular[:, None] * history["boundary_correction_coefficients"]
            extra = np.flatnonzero((ell > 12) & (ell <= int(history["lower_potential_degree"])))
            normal_modes[extra, basis.coefficient_count + np.arange(len(extra))] = 1 + ell[
                extra
            ] / (ell[extra] + 1) * (INNER / OUTER) ** (2 * ell[extra] + 1)
            if "lower_interface_coefficients" in history:
                lb = SHBasis(
                    int(history["lower_interface_degree"]),
                    int(history["lower_interface_degree"]),
                    legendre_method="scipy",
                )
                jump = history["lower_interface_coefficients"][np.asarray(lb.n) <= cutoff]
                q = -ell[:, None] * (ell[:, None] + 1) / (INNER * (2 * ell[:, None] + 1)) * jump
                normal_modes[:, int(history["lower_interface_start"]) : start] = (
                    1 + ell / (ell + 1) * (INNER / OUTER) ** (2 * ell + 1)
                )[:, None] * q
        for region, leg, lower, probe_path in [
            ("cap", 0, False, None),
            ("cap", 0, True, None),
            ("closed", 0, True, None),
            ("closed", 1, True, None),
            *[("cap", int(leg), False, Path(path)) for leg, path in args.upper_probe],
        ]:
            extra_table = None if probe_path is None else dict(np.load(probe_path))
            steps = (
                (4e-4, 2e-4)
                if probe_path is None
                else (float(extra_table["labels"][0, 0] - extra_table["labels"][2, 0]),)
            )
            for step in steps:
                prefix = f"{region}_{leg}_{int(lower)}_{step}_"
                table = (
                    extra_table
                    if probe_path is not None
                    else {
                        k.removeprefix(prefix): v for k, v in maps.items() if k.startswith(prefix)
                    }
                )
                if adapted and not lower and "curl_free_current" not in table:
                    if probe_path is not None:
                        raise ValueError("Supply the independently prepared CF current probe.")
                    with np.load(Path(__file__).parent / "boundary-current-probe-0.npz") as cf:
                        # The larger stencil needs its own source map.
                        if step != 2e-4:
                            continue
                        np.testing.assert_array_equal(table["points"], cf["points"])
                        table["curl_free_current"] = cf["curl_free_current"]
                _, jac = tube_jacobian(geometry[region], table["labels"])
                expected_labels = table["labels"][0] + np.vstack(
                    (
                        np.zeros(3),
                        step * np.array([-2, -1, 1, 2])[:, None] * [1, 0, 0],
                        step * np.array([-2, -1, 1, 2])[:, None] * [0, 1, 0],
                    )
                )
                np.testing.assert_allclose(table["labels"], expected_labels, atol=1e-14, rtol=0)
                jac = jac[:, :, leg]
                old_B, old_K = history_fields(reference, table, basis)
                B0 = old_B @ history["reference_embedding"]
                K = None if old_K is None else old_K @ history["reference_embedding"]
                lower_degree = int(history.get("lower_potential_degree", 12))
                lower_basis = SHBasis(lower_degree, lower_degree, legendre_method="scipy")
                added_lower = np.asarray(lower_basis.n) > 12
                lower_count = lower_basis.coefficient_count
                lower_extra = slice(basis.coefficient_count, lower_count)
                if np.any(added_lower):
                    B0[..., lower_extra] = lower_boundary_potential_field(
                        table["points"], lower_basis
                    )[..., added_lower]
                    if K is not None:
                        _, n, _, G = spherical_arrays(table["points"], lower_basis)
                        ell = np.asarray(lower_basis.n)[added_lower]
                        K[..., lower_extra] = -np.cross(
                            n,
                            (G[..., added_lower] * ((2 * ell + 1) / (ell * (ell + 1)))).transpose(
                                2, 0, 1
                            ),
                        ).transpose(1, 2, 0)
                lower_regional = slice(lower_count, start)
                if "lower_interface_coefficients" in history:
                    if lower:
                        _, G = lower_interface_traces(
                            table["labels"],
                            np.full(len(jac), int(region == "cap")),
                            np.full(len(jac), leg),
                            jac,
                            radial_degree=int(history["lower_interface_order"]),
                            longitude_degree=12,
                            logarithmic=bool(history.get("lower_interface_logarithmic", False)),
                            shared_footprints=bool(
                                history.get("lower_interface_shared_footprints", False)
                            ),
                            radial_intervals=history.get("lower_interface_intervals"),
                        )
                        G = G @ history["lower_interface_coordinates"]
                        G -= (
                            spherical_arrays(table["points"], lower_basis)[3]
                            @ history["lower_interface_projection"]
                            / INNER
                        )
                        K[..., lower_regional] = np.cross(
                            table["points"] / INNER, G.transpose(2, 0, 1)
                        ).transpose(1, 2, 0)
                exact_gradient = None
                if not lower:
                    if str(history.get("upper_potential_space", "regional")) == "enriched":
                        _, exact_gradient = enriched_potential_traces(
                            table["points"],
                            table["labels"],
                            np.full(len(jac), leg),
                            jac,
                            SHBasis(16, 16, legendre_method="scipy"),
                            interface_order=int(history["upper_interface_radial_degree"]),
                            longitude_degree=int(history["upper_interface_longitude_degree"]),
                        )
                        exact_gradient = exact_gradient @ history["upper_potential_coordinates"]
                    else:
                        _, exact_gradient = interface_potential_traces(
                            table["labels"],
                            np.full(len(jac), leg),
                            jac,
                            radial_degree=int(history["upper_interface_radial_degree"]),
                            longitude_degree=int(history["upper_interface_longitude_degree"]),
                        )
                for degree in (32, 48, 64):
                    keep = np.asarray(full_basis.n) <= degree
                    B = B0.copy()
                    if "lower_interface_coefficients" in history:
                        lb = SHBasis(degree, degree, legendre_method="scipy")
                        ln = np.asarray(lb.n)
                        all_lb = SHBasis(
                            int(history["lower_interface_degree"]),
                            int(history["lower_interface_degree"]),
                            legendre_method="scipy",
                        )
                        jump = history["lower_interface_coefficients"][
                            np.asarray(all_lb.n) <= degree
                        ]
                        q = (
                            -ln[:, None]
                            * (ln[:, None] + 1)
                            / (INNER * (2 * ln[:, None] + 1))
                            * jump
                        )
                        B[..., lower_regional] = (
                            lower_boundary_potential_field(table["points"], lb) @ q
                        )
                    continuation = harmonic_potential_field(
                        table["points"], SHBasis(degree, degree, legendre_method="scipy"), C[keep]
                    )
                    B[..., regional] = continuation
                    if adapted:
                        correction_degree = min(degree, int(history["boundary_correction_degree"]))
                        correction_basis = SHBasis(
                            correction_degree, correction_degree, legendre_method="scipy"
                        )
                        saved_basis = SHBasis(
                            int(history["boundary_correction_degree"]),
                            int(history["boundary_correction_degree"]),
                            legendre_method="scipy",
                        )
                        selected = np.asarray(saved_basis.n) <= correction_degree
                        correction = harmonic_potential_field(
                            table["points"],
                            correction_basis,
                            history["boundary_correction_coefficients"][selected],
                        )
                        B += correction
                    load_B = B.copy()
                    if exact_gradient is not None:
                        load_B[..., regional] = exact_gradient
                    if adapted and not lower:
                        load_B.fill(0)
                        load_B[..., regional] = exact_gradient
                        load_B[..., -history["coordinates"].shape[1] :] = (
                            upper_boundary_source_field(table) @ history["coordinates"]
                        )
                    _, E, drive = boundary_electric(
                        field, table["points"], load_B, sheet_current=K
                    )
                    electric = E @ history["state"].T + drive[..., None] * drive_amplitude(
                        history["times"]
                    )
                    derivative = np.einsum(
                        "s,asct->act", [1, -8, 8, -1], electric[1:].reshape(2, 4, 3, -1)
                    ) / (12 * step)
                    radius = np.linalg.norm(table["points"][0])
                    normal = table["points"][0] / radius
                    area = normal @ np.cross(jac[0, 0], jac[0, 1])
                    curl = (jac[0, 1] @ derivative[0] - jac[0, 0] @ derivative[1]) / area
                    rate = normal @ B[0] @ history["rate"].T
                    continued_rate = rate.copy()
                    if adapted and not lower:
                        Y = spherical_arrays(table["points"][:1], correction_basis)[2][0]
                        # Exterior multipoles obey b_r=-(l+1)psi/R.
                        # Removing their regular continuation gives
                        # b'_r=2*b_r+psi/R. Only the smoother scalar
                        # trace uses an expansion; b_r is direct.
                        normal_map = (
                            2 * (normal @ B0[0])
                            + Y
                            @ history["outer_exterior_potential_coefficients"][selected]
                            / OUTER
                        )
                        normal_map[regional] = normal @ continuation[0]
                        normal_map[lower_extra] = normal @ B0[0, :, lower_extra]
                        if "lower_interface_coefficients" in history:
                            normal_map[lower_regional] = normal @ B[0, :, lower_regional]
                        rate = normal_map @ history["rate"].T
                    row = dict(
                        history=str(path),
                        region=region,
                        leg=leg,
                        lower=lower,
                        step=step,
                        continuation_degree=degree,
                        probe_labels=table["labels"][0].tolist(),
                        normal_rate=rate.tolist(),
                        electric_curl=curl.tolist(),
                        defect=(rate + curl).tolist(),
                        steady_curl=float(curl[0]),
                        evolving_defect_time_norm=float(
                            np.linalg.norm(
                                (
                                    (rate + curl)
                                    - drive_amplitude(history["times"]) * (rate[0] + curl[0])
                                )[1:]
                            )
                            / np.linalg.norm(rate[1:])
                        ),
                        relative_rate_time_norm=float(
                            np.linalg.norm((rate + curl)[1:]) / np.linalg.norm(rate[1:])
                        ),
                    )
                    if exact_gradient is not None:
                        tangential = (
                            continuation
                            - normal[None, :, None]
                            * np.einsum("c,pcm->pm", normal, continuation)[:, None]
                        )
                        delta = (tangential[0] - exact_gradient[0]) @ history["state"][
                            :, regional
                        ].T
                        exact = exact_gradient[0] @ history["state"][:, regional].T
                        row["potential_trace_relative_error"] = float(
                            np.linalg.norm(delta) / np.linalg.norm(exact)
                        )
                    if adapted:
                        row["boundary_correction_degree"] = correction_degree
                        row["normal_trace_identity_vs_continuation_relative"] = float(
                            np.linalg.norm((rate - continued_rate)[1:]) / np.linalg.norm(rate[1:])
                        )
                    if lower and normal_modes is not None:
                        modal_rate = (
                            spherical_arrays(table["points"][:1], modal_basis)[2][0]
                            @ normal_modes
                            @ history["rate"].T
                        )
                        row["energy_cutoff_normal_rate"] = modal_rate.tolist()
                        row["energy_cutoff_vs_direct_rate_time_norm"] = float(
                            np.linalg.norm((modal_rate - rate)[1:]) / np.linalg.norm(rate[1:])
                        )
                        row["modal_faraday_control_time_norm"] = float(
                            np.linalg.norm((modal_rate + curl)[1:]) / np.linalg.norm(rate[1:])
                        )
                    rows.append(row)
                    print(
                        path.name,
                        region,
                        leg,
                        lower,
                        degree,
                        row["relative_rate_time_norm"],
                        flush=True,
                    )
    paths = [
        Path(__file__),
        reference_path,
        maps_path,
        geometry_path,
        *args.history,
        *[Path(path) for _, path in args.upper_probe],
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    if args.modal_control:
        paths.append(energy_path)
    args.output.write_text(
        json.dumps(
            dict(
                results=rows,
                full_model_accepted=False,
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
