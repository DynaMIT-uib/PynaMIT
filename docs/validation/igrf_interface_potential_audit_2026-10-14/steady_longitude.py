"""Locate the steady electric-curl defect in apex-longitude modes.

These are geographic apex-chart Fourier modes, not magnetic longitude
or geographic spherical-harmonic order. Differentiate the physical
electric law on off-grid rings. Sources use their existing interpolant;
this diagnoses representation and does not certify source quadrature.
Ring Fourier power is unweighted in chart longitude, not a global
surface-area error norm. No residual is fed back into a solve.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scipy.linalg import solve
from scripts.tools.check_igrf_boundary_work import (
    evaluate_lower_source_interpolant,
    upper_boundary_source_field,
)
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_interface_potential import (
    enriched_potential_traces,
    lower_interface_traces,
)
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric, spherical_arrays
from scripts.tools.check_igrf_tube_field import tube_jacobian


def main():
    """Inspect a fixed steady solution, without increasing its space."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument(
        "--components",
        action="store_true",
        help="Separate FAC, tied lifting and free-potential curls before summing; no refit.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed diagnostic.")
    report = json.loads(args.steady.read_text())
    options = report["options"]
    if args.components and not all(
        k in options for k in ("closed_current_sources", "cap_current_sources")
    ):
        parser.error("Family attribution requires the recorded closed/cap enrichment layout.")
    paths = [
        args.steady,
        args.steady.with_suffix(".npz"),
        *[Path(options[k]) for k in ("reference", "harmonics", "geometry", "lower", "upper")],
    ]
    if "closed_current_sources" in options:
        paths.append(Path(options["closed_current_sources"]))
    if "cap_current_sources" in options:
        paths.append(Path(options["cap_current_sources"]))
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    for path in paths[2:]:
        if provenance[str(path)] != report["provenance"][str(path)]:
            parser.error(f"Changed solve input: {path}")
    if provenance[str(paths[1])] != report["sha256"]:
        parser.error("Steady coefficients do not match the report.")
    h, solved, geometry, source = (
        dict(np.load(p)) for p in (paths[2], paths[1], paths[4], paths[5])
    )
    h.update(
        {
            k.removeprefix("trial_"): v
            for k, v in solved.items()
            if k.startswith("trial_") and k != "trial_projection"
        }
    )
    basis = SHBasis(
        int(h["lower_potential_degree"]), int(h["lower_potential_degree"]), legendre_method="scipy"
    )
    ell = np.asarray(basis.n)
    if "trial_projection" in solved:
        projection = solved["trial_projection"]
    else:
        with np.load(paths[3]) as data:
            full = SHBasis(int(data["degree"]), int(data["degree"]), legendre_method="scipy")
            projection = data["coefficients"][
                np.asarray(full.n) <= int(h["lower_potential_degree"])
            ]
    state = solved["state"]
    count, lower_count = solved["coordinates"].shape[1], int(h["upper_interface_start"])
    paired = None
    if "paired_lower_coordinates" in h:
        if args.components:
            parser.error("Family attribution is not defined for the rejected paired trial.")
        size = len(h["paired_lower_coordinates"])
        paired = h["paired_lower_coordinates"] @ state[-size:]
        state = state[:-size].copy()
        state[:lower_count] -= h["paired_lower_projection"] @ paired
    raw_regional = h["lower_interface_coordinates"] @ state[len(ell) : lower_count]
    ordered = np.r_[np.flatnonzero(ell <= 12), np.flatnonzero(ell > 12)]
    native = np.empty(len(ell))
    native[ordered] = state[: len(ell)]
    native *= -(2 * ell + 1) / (ell * (ell + 1))
    overlap = projection @ raw_regional / INNER
    harmonic_trial = "lower_potential_harmonics" in h
    if harmonic_trial:
        degree = int(h["lower_potential_harmonic_degree"])
        basis = SHBasis(degree, degree, legendre_method="scipy")
        coefficients = h["lower_potential_harmonics"] / INNER
        native = coefficients[:, : len(ell)] @ state[: len(ell)]
        overlap = -coefficients[:, len(ell) :] @ state[len(ell) : lower_count]
        raw_regional = np.empty(0)
    first = lower_count + len(h["upper_potential_coordinates"])
    amplitudes = state[first : first + count]
    current = source["sheet_current"] @ (solved["coordinates"] @ amplitudes)
    current_parts = [current.copy(), np.zeros_like(current), np.zeros_like(current)]
    family_currents = [current.copy()]
    family_columns = [np.arange(first, first + count)]
    lifting = source["footprint_potential"][:, 4:7] @ (solved["lifting"] @ amplitudes)
    current_end = first + count
    if "closed_current_sources" in options:
        with np.load(options["closed_current_sources"]) as extra:
            for key in ("points", "labels", "region", "leg", "weights"):
                tolerance = (
                    64 * np.finfo(float).eps * np.max(abs(source[key]))
                    if key in ("points", "weights")
                    else 0
                )
                np.testing.assert_allclose(extra[key], source[key], atol=tolerance, rtol=0)
            closed_count = extra["closed_current"].shape[-1]
            current_parts[1] = (
                extra["closed_current"] @ state[current_end : current_end + closed_count]
            )
            if args.components:
                p, m = options["closed_degree"], options["closed_longitude_degree"]
                added = np.ones((p + 1, 2 * m + 1), dtype=bool)
                added[:4, :25] = False
                azimuthal_order = np.broadcast_to(
                    np.r_[0, np.repeat(np.arange(1, m + 1), 2)], added.shape
                )[added]
                for mask in (azimuthal_order > 12, azimuthal_order <= 12):
                    columns = current_end + np.flatnonzero(mask)
                    family_columns.append(columns)
                    family_currents.append(extra["closed_current"][..., mask] @ state[columns])
            current += current_parts[1]
            current_end += closed_count
    upper_source = dict(np.load(paths[6]))
    upper_current = upper_boundary_source_field(upper_source) @ (
        solved["coordinates"] @ amplitudes
    )
    if "cap_current_sources" in options:
        with np.load(options["cap_current_sources"]) as extra:
            for domain, table in (("inner", source), ("upper", upper_source)):
                for key in ("points", "labels", "region", "leg", "weights"):
                    np.testing.assert_array_equal(extra[domain + "_" + key], table[key])
            current_parts[2] = extra["inner_cap_current"] @ state[current_end:]
            family_currents.append(current_parts[2])
            family_columns.append(np.arange(current_end, len(state)))
            current += current_parts[2]
            upper_current += extra["upper_cap_current"] @ state[current_end:]
            if paired is not None:
                lifting += extra["inner_cap_current"] @ paired
    values = np.stack((*current_parts, lifting, *family_currents), axis=-1)
    component_names = [
        "original_fac",
        "added_closed_fac",
        "added_cap_fac",
        "tied_lifting",
        "native_potential",
        "regional_potential",
    ]
    if args.components:
        # Attribute the residual to its forcing, not arbitrary native /
        # regional cancellations. Linearity gives the lower potential
        # response to each retained current family with every other
        # coefficient held at its SAME saved steady value. The sum is
        # the saved potential: no corrected state is substituted.
        np.testing.assert_array_equal(solved["f"][:lower_count], 0)
        rhs = np.column_stack(
            [-solved["D"][:lower_count, columns] @ state[columns] for columns in family_columns]
        )
        potential_parts = solve(solved["D"][:lower_count, :lower_count], rhs)
        np.testing.assert_allclose(
            potential_parts.sum(axis=1), state[:lower_count], rtol=2e-7, atol=2e-16
        )
        regional_parts = h["lower_interface_coordinates"] @ potential_parts[len(ell) :]
        smooth_parts = np.empty((len(ell), len(family_columns)))
        smooth_parts[ordered] = potential_parts[: len(ell)]
        smooth_parts *= (-(2 * ell + 1) / (ell * (ell + 1)))[:, None]
        smooth_parts -= projection @ regional_parts / INNER
        if harmonic_trial:
            smooth_parts = coefficients @ potential_parts
            regional_parts = np.empty((0, len(family_columns)))
    upper_potential = h["upper_potential_coordinates"] @ state[lower_count:first]
    field, rows, mapping = igrf_snapshot(), [], []
    v = (np.arange(128) + 0.37) * 2 * np.pi / 128
    for name, angle in (
        ("closed", 0.35),
        ("closed", 0.8),
        ("closed", 1.3),
        ("cap", 0.15),
        ("cap", 0.4),
    ):
        chart = dict(
            region=name,
            **{k: geometry[f"{name}_{k}"] for k in ("coefficients", "derivatives", "orders")},
        )
        endpoints = []
        for leg in (0, 1):
            for step in (2e-4, 1e-4):
                offsets = np.vstack(
                    (
                        np.zeros(3),
                        [k * step * axis for axis in np.eye(3)[:2] for k in (-2, -1, 1, 2)],
                    )
                )
                labels = (
                    np.column_stack((np.full(128, angle), v, np.ones(128)))[:, None] + offsets
                ).reshape(-1, 3)
                points, jac = tube_jacobian(chart, labels)
                points, jac = points[:, leg], jac[:, :, leg]
                regions, legs = np.full(len(points), int(name == "cap")), np.full(len(points), leg)
                particular = evaluate_lower_source_interpolant(
                    values, source, labels, regions, legs
                )
                if raw_regional.size:
                    _, regional = lower_interface_traces(
                        labels,
                        regions,
                        legs,
                        jac,
                        radial_degree=int(h["lower_interface_order"]),
                        longitude_degree=int(h.get("lower_interface_longitude_degree", 12)),
                        logarithmic=bool(h["lower_interface_logarithmic"]),
                        shared_footprints=bool(h["lower_interface_shared_footprints"]),
                        radial_intervals=int(h["lower_interface_intervals"]),
                        hermite_traces=bool(h.get("lower_interface_hermite_traces", False)),
                    )
                else:
                    regional = np.empty((len(points), 3, 0))
                G = spherical_arrays(points, basis)[3]
                gradient = G @ (native - overlap) + regional @ raw_regional
                K = particular[..., :3].sum(axis=-1) + np.cross(
                    points / INNER, gradient + particular[..., 3]
                )
                _, E, _ = boundary_electric(
                    field, points, K[..., None], sheet_current=K[..., None]
                )
                E = E[..., 0].reshape(128, 9, 3)
                derivative = np.einsum(
                    "s,qasc->qac", [1, -8, 8, -1], E[:, 1:].reshape(128, 2, 4, 3)
                ) / (12 * step)
                ja, jv, n = jac[::9, 0], jac[::9, 1], points[::9] / INNER
                curl = (
                    np.einsum("qc,qc->q", jv, derivative[:, 0])
                    - np.einsum("qc,qc->q", ja, derivative[:, 1])
                ) / np.einsum("qc,qc->q", n, np.cross(ja, jv))
                modes = np.fft.rfft(curl) / len(v)
                power = abs(modes) ** 2
                power[1:-1] *= 2
                rows.append(
                    dict(
                        region=name,
                        angle=angle,
                        leg=leg,
                        step=step,
                        curl_rms=float(np.sqrt(np.mean(curl**2))),
                        relative_electric_scale=float(
                            INNER * np.linalg.norm(curl) / np.linalg.norm(E[:, 0])
                        ),
                        mode_power=power.tolist(),
                        fraction_above_12=float(power[13:].sum() / power.sum()),
                        dominant_modes=np.argsort(power)[-8:][::-1].tolist(),
                    )
                )
                if args.components:
                    loads = np.concatenate(
                        (
                            particular[..., :3],
                            np.stack(
                                [
                                    np.cross(points / INNER, g)
                                    for g in (
                                        particular[..., 3],
                                        G @ native,
                                        regional @ raw_regional - G @ overlap,
                                    )
                                ],
                                axis=-1,
                            ),
                        ),
                        axis=-1,
                    )
                    np.testing.assert_allclose(loads.sum(axis=-1), K, rtol=2e-12, atol=1e-18)
                    _, parts, _ = boundary_electric(field, points, loads, sheet_current=loads)
                    parts = parts.reshape(128, 9, 3, len(component_names))
                    derivatives = np.einsum(
                        "s,qascj->qacj",
                        [1, -8, 8, -1],
                        parts[:, 1:].reshape(128, 2, 4, 3, len(component_names)),
                    ) / (12 * step)
                    curls = (
                        np.einsum("qc,qcj->qj", jv, derivatives[:, 0])
                        - np.einsum("qc,qcj->qj", ja, derivatives[:, 1])
                    ) / np.einsum("qc,qc->q", n, np.cross(ja, jv))[:, None]
                    fourier = np.fft.rfft(curls, axis=0) / len(v)
                    gram = curls.T @ curls / len(v)
                    rows[-1].update(
                        component_curl_rms=np.sqrt(np.diag(gram)).tolist(),
                        component_curl_gram=gram.tolist(),
                        component_mode_real=fourier.real.tolist(),
                        component_mode_imag=fourier.imag.tolist(),
                        component_sum_curl_rms=float(
                            np.linalg.norm(curls.sum(axis=-1)) / np.sqrt(len(v))
                        ),
                        component_sum_roundoff_rms=float(
                            np.linalg.norm(curls.sum(axis=-1) - curl) / np.sqrt(len(v))
                        ),
                    )
                    response_gradient = G @ smooth_parts + regional @ regional_parts
                    response_gradient[..., 0] += particular[..., 3]
                    response_load = particular[..., 4:] + np.cross(
                        points / INNER, response_gradient.transpose(2, 0, 1)
                    ).transpose(1, 2, 0)
                    _, response_E, _ = boundary_electric(
                        field, points, response_load, sheet_current=response_load
                    )
                    response_E = response_E.reshape(128, 9, 3, len(family_columns))
                    derivative = np.einsum(
                        "s,qascj->qacj",
                        [1, -8, 8, -1],
                        response_E[:, 1:].reshape(128, 2, 4, 3, len(family_columns)),
                    ) / (12 * step)
                    response_curl = (
                        np.einsum("qc,qcj->qj", jv, derivative[:, 0])
                        - np.einsum("qc,qcj->qj", ja, derivative[:, 1])
                    ) / np.einsum("qc,qc->q", n, np.cross(ja, jv))[:, None]
                    response_fourier = np.fft.rfft(response_curl, axis=0) / len(v)
                    rows[-1].update(
                        closure_family_curl_rms=np.sqrt(
                            np.mean(response_curl**2, axis=0)
                        ).tolist(),
                        closure_family_curl_gram=(
                            response_curl.T @ response_curl / len(v)
                        ).tolist(),
                        closure_family_mode_real=response_fourier.real.tolist(),
                        closure_family_mode_imag=response_fourier.imag.tolist(),
                        closure_family_sum_difference_rms=float(
                            np.linalg.norm(response_curl.sum(axis=-1) - curl) / np.sqrt(len(v))
                        ),
                    )
                print(
                    {
                        k: v
                        for k, v in rows[-1].items()
                        if k
                        not in (
                            "mode_power",
                            "component_curl_gram",
                            "component_mode_real",
                            "component_mode_imag",
                            "closure_family_curl_gram",
                            "closure_family_mode_real",
                            "closure_family_mode_imag",
                        )
                    },
                    flush=True,
                )
            endpoints.append((E[:, 0], jac[::9], points[::9]))
        if name == "closed":
            pairs = [(0, endpoints[0], endpoints[1])]
        else:
            pairs = []
            labels = np.column_stack((np.full(len(v), angle), v, np.zeros(len(v))))
            points, jac = tube_jacobian(chart, labels)
            for leg in (0, 1):
                x, J = points[:, leg], jac[:, :, leg]
                legs = np.full(len(v), leg)
                # Upper and lower cap sources use exactly the same
                # sin(angle)/periodic polar interpolation. Only closed
                # lower sources use the different dipole-mu branch.
                magnetic = evaluate_lower_source_interpolant(
                    upper_current, upper_source, labels, np.ones(len(v), int), legs
                )
                _, G = enriched_potential_traces(
                    x,
                    labels,
                    legs,
                    J,
                    SHBasis(16, 16, legendre_method="scipy"),
                    interface_order=int(h["upper_interface_radial_degree"]),
                    longitude_degree=12,
                )
                magnetic += G @ upper_potential
                _, E, drive = boundary_electric(field, x, magnetic[..., None])
                pairs.append((leg, (E[..., 0] + drive, J, x), endpoints[leg]))
        for leg, endpoint0, endpoint1 in pairs:
            E0, J0, _ = endpoint0
            E1, J1, points = endpoint1
            covector = np.einsum("qac,qc->qa", J1[:, :2], E1) - np.einsum(
                "qac,qc->qa", J0[:, :2], E0
            )
            b = field(points)[0]
            b /= np.linalg.norm(b, axis=-1)[:, None]
            defect = np.linalg.solve(
                np.concatenate((J1[:, :2], b[:, None]), axis=1),
                np.column_stack((covector, np.zeros(len(v))))[..., None],
            )[..., 0]
            modes = np.fft.rfft(covector, axis=0) / len(v)
            power = np.sum(abs(modes) ** 2, axis=-1)
            power[1:-1] *= 2
            mapping.append(
                dict(
                    region=name,
                    angle=angle,
                    leg=leg,
                    relative_electric_norm=float(np.linalg.norm(defect) / np.linalg.norm(E1)),
                    covector_mode_power=power.tolist(),
                    fraction_above_12=float(power[13:].sum() / power.sum()),
                    dominant_modes=np.argsort(power)[-8:][::-1].tolist(),
                )
            )
            print(
                "Endpoint mapping",
                {k: v for k, v in mapping[-1].items() if k != "covector_mode_power"},
                flush=True,
            )
    provenance[str(Path(__file__))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                component_names=component_names if args.components else None,
                closure_family_names=[
                    "original_fac",
                    "closed_longitude_above_12",
                    "closed_radial_above_3",
                    "added_cap_fac",
                ]
                if args.components
                else None,
                full_model_accepted=False,
                rows=rows,
                mapping=mapping,
                provenance=provenance,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
