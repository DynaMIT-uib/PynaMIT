"""Compare matched IGRF trial spaces with complete toroidal ribbons.

This fixed experiment separates native-potential, closed-FAC and
bounded cap-FAC resolution. It never selects a model by its residual
or treats a small energy error as evidence of pointwise Faraday.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_tube_field import tube_jacobian


def matched_record(path, digest, times):
    """Reject diagnostic evidence belonging to another trajectory."""
    record = json.loads(path.read_text())
    if record["history_sha256"] != digest:
        raise ValueError(f"Different trajectory: {path}")
    if "times" in record:
        np.testing.assert_array_equal(record["times"], times)
    return record


def relative_ribbon_defect(flux, row, geometry, field, boundaries):
    """Relative E mismatch from flux and independently checked ends."""
    region, angle, longitude, leg = (row[key] for key in ("region", "angle", "longitude", "leg"))
    labels = np.array([[angle, longitude, 1.0]])
    points, jac = tube_jacobian(geometry[region], labels)
    if region == "closed":
        end_leg, start_leg = 1, 0
        start_jac = jac[0, :2, start_leg]
    else:
        end_leg = start_leg = leg
        labels[0, 2] = 0
        start_jac = tube_jacobian(geometry[region], labels)[1][0, :2, leg]
    electric = []
    for side, lower in ((start_leg, region == "closed"), (end_leg, True)):
        boundary = next(
            b
            for b in boundaries
            if all(b[key] == row[key] for key in ("region", "angle", "longitude"))
            and b["leg"] == side
            and b["lower"] == lower
            and b["degree"] == row["degree"]
        )
        electric.append(np.asarray(boundary["electric"]).T)
    E0, E1 = electric
    b0 = field(points[:, end_leg])[0][0]
    b0 /= np.linalg.norm(b0)
    end_jac = jac[0, :2, end_leg]
    covector = end_jac @ E1 - start_jac @ E0 + flux
    defect = np.linalg.solve(
        np.vstack((end_jac, b0)), np.vstack((covector, np.zeros(E1.shape[1])))
    )
    scale = np.maximum(np.linalg.norm(E1, axis=0), np.linalg.norm(E1 - defect, axis=0))
    return np.linalg.norm(defect, axis=0) / scale


def main():
    """Tabulate the complete declared refinement comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normal-fields", type=Path, required=True)
    parser.add_argument(
        "--endpoint-refinement",
        type=Path,
        help="Independent finer endpoint quadrature on the full reference history.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite completed refinement evidence.")
    directory = Path(__file__).parent
    # Native lower degree, closed radial degree, cap radial degree.
    cases = [
        (
            (24, 4, 5),
            "joint-surface-energy-native24-p4",
            "native24-p4-endpoints-refined",
            "native24-p4-complete-lower",
            "native24-p4-complete-toroidal",
            "native24-p4-independent-energy",
        ),
        (
            (24, 5, 5),
            "joint-surface-energy-native24-p5",
            "native24-p5-endpoints-refined",
            "native24-p5-complete-lower",
            "native24-p5-complete-toroidal",
            "native24-p5-independent-energy",
        ),
        (
            (32, 4, 5),
            "joint-surface-energy-closed-p4",
            "joint-surface-energy-closed-p4-boundaries",
            "closed-p4-complete-lower",
            "closed-p4-complete-toroidal",
            "joint-surface-energy-closed-p4-independent-energy",
        ),
        (
            (32, 5, 4),
            "joint-surface-energy-cap-p4",
            "cap-p4-endpoints-refined",
            "cap-p4-complete-lower",
            "cap-p4-complete-toroidal",
            "cap-p4-independent-energy",
        ),
        (
            (32, 5, 5),
            "joint-surface-energy-q8-moments40",
            "joint-surface-energy-q8-moments40-boundaries",
            "joint-surface-energy-q8-moments40-complete-lower-normal",
            "ribbon-complete-toroidal-q18-r48",
            "joint-surface-energy-q8-moments40-independent-energy",
        ),
    ]
    provenance = {str(Path(__file__)): hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    fields_report = json.loads(args.normal_fields.with_suffix(".json").read_text())
    if (
        hashlib.sha256(args.normal_fields.read_bytes()).hexdigest()
        != fields_report["provenance"][str(args.normal_fields)]
    ):
        parser.error("Changed current-normal evaluation maps.")
    with np.load(args.normal_fields) as fields:
        normal_maps, represented_maps, rules = (
            fields[key] for key in ("normal_maps", "represented_maps", "rules")
        )
        probe_indices = {tuple(probe): i for i, probe in enumerate(fields["probes"])}
        source_coordinates = fields["coordinates"]
        normals = fields["points"] / np.linalg.norm(fields["points"], axis=1)[:, None]
        geometry_hash = str(fields["geometry_hash"])
    for p in (args.normal_fields, args.normal_fields.with_suffix(".json")):
        provenance[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    results = []
    reference_path = directory / (cases[-1][1] + ".npz")
    reference_report = json.loads(reference_path.with_suffix(".json").read_text())
    steady = json.loads(Path(reference_report["options"]["steady"]).read_text())
    geometry_path = Path(steady["options"]["geometry"])
    if hashlib.sha256(geometry_path.read_bytes()).hexdigest() != geometry_hash:
        parser.error("Changed ribbon geometry.")
    provenance[str(geometry_path)] = geometry_hash
    with np.load(geometry_path) as data:
        geometry = {
            region: dict(
                region=region,
                **{
                    key: data[f"{region}_{key}"]
                    for key in ("coefficients", "derivatives", "orders")
                },
            )
            for region in ("closed", "cap")
        }
    field = igrf_snapshot()
    with np.load(reference_path) as reference:
        H, D, f = (reference[k] for k in ("H", "D", "f"))
        current_normal = reference["current_normal"]
        times, state, rate = (reference[k] for k in ("times", "state", "rate"))
        for degrees, history, boundary, lower, ribbon, energy in cases:
            path = directory / (history + ".npz")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            report = json.loads(path.with_suffix(".json").read_text())
            if digest != report["sha256"]:
                raise ValueError(f"Changed history: {path}")
            steady = json.loads(Path(report["options"]["steady"]).read_text())
            if report["provenance"][steady["options"]["geometry"]] != geometry_hash:
                raise ValueError("Normal-field maps use a different geometry.")
            paths = [path, path.with_suffix(".json")]
            paths += [directory / (name + ".json") for name in (boundary, lower, ribbon)]
            b, p, r = [matched_record(p, digest, times) for p in paths[2:]]
            original_endpoint_path = Path(p["options"]["checks"])
            original_endpoints = matched_record(original_endpoint_path, digest, times)
            paths.append(original_endpoint_path)
            energy_path = directory / (energy + ".json")
            matched_record(energy_path, digest, times)
            paths.append(energy_path)
            with np.load(path) as h:
                for key, value in (
                    ("H", H),
                    ("D", D),
                    ("f", f),
                    ("times", times),
                    ("current_normal", current_normal),
                ):
                    np.testing.assert_array_equal(h[key], value, err_msg=f"Different {key}")
                distances = {}
                for name, values, ref in (("state", h["state"], state), ("rate", h["rate"], rate)):
                    delta = values - ref
                    # Exclude equilibrium, whose exact rate is zero.
                    selected = slice(1, None) if name == "rate" else slice(None)
                    metric = H if name == "rate" else (D + D.T) / 2
                    squared = np.einsum("ti,it->t", delta, metric @ delta.T)
                    scale = np.einsum("ti,it->t", ref, metric @ ref.T)
                    distances[name] = np.sqrt(squared[selected] / scale[selected]).tolist()
                coordinates = (
                    len(h["evolved_coordinates"]) if "evolved_coordinates" in h else len(H)
                )
                current_rates = h["rate"][:, -normal_maps.shape[-1] :].T
            width = (
                2
                * max(
                    12,
                    steady["options"]["closed_longitude_degree"],
                    steady["options"]["cap_longitude_degree"],
                )
                + 1
            )
            sheet_rates = (source_coordinates @ current_rates)[-2 * width :]
            sheet_error = fields_report["sheet_quadrature"]["total_error_estimate"] * np.sum(
                abs(sheet_rates), axis=0
            )
            source_order = max(row["order"] for row in p["lower_normal_control"])
            normal = [row for row in p["lower_normal_control"] if row["order"] == source_order]
            direct_normal = []
            for row in normal:
                probe = (int(row["region"] == "cap"), row["angle"], row["longitude"], row["leg"])
                index = probe_indices[probe]
                change = (normal_maps[:, index] - represented_maps[index]) @ current_rates
                rates = np.asarray(row["corrected_total_rate"]) + change
                boundary = next(
                    item
                    for item in b["boundaries"]
                    if item["lower"]
                    and item["degree"] == 96
                    and all(
                        item[key] == row[key] for key in ("region", "angle", "longitude", "leg")
                    )
                )
                defect = rates + boundary["electric_curl"]
                finest = np.flatnonzero(np.all(rules == rules.max(axis=0), axis=1))[0]
                scale = np.linalg.norm(rates[finest, 1:])
                direct_normal.append(
                    dict(
                        **{key: row[key] for key in ("region", "angle", "longitude", "leg")},
                        rules=rules.tolist(),
                        relative_faraday=(
                            np.linalg.norm(defect[:, 1:], axis=1)
                            / np.linalg.norm(rates[:, 1:], axis=1)
                        ).tolist(),
                        normal_rate_change_to_finest=(
                            np.linalg.norm(rates[:, 1:] - rates[finest, 1:], axis=1) / scale
                        ).tolist(),
                        finest_rate=rates[finest].tolist(),
                        finest_defect=defect[finest].tolist(),
                        propagated_sheet_error_estimate=float(
                            np.linalg.norm(sheet_error[1:]) * np.sum(abs(normals[index])) / scale
                        ),
                        relative_faraday_with_finite_current=float(
                            np.linalg.norm(
                                (
                                    np.asarray(row["corrected_total_rate"])
                                    + boundary["electric_curl"]
                                )[1:]
                            )
                            / np.linalg.norm(np.asarray(row["corrected_total_rate"])[1:])
                        ),
                    )
                )
            upper = [row for row in b["boundaries"] if not row["lower"] and row["degree"] == 96]
            probes = []
            for row in r["results"]:
                complete = max(row["complete_toroidal"], key=lambda x: x["source_order"])
                flux = (
                    np.asarray(row["poloidal_current_flux"])
                    + row["upper_flux"]
                    + row["complete_lower_flux"]
                    + np.asarray(complete["complete_flux"])
                )
                # Verify the saved flux against its original endpoints
                # before using the refined electric derivatives.
                np.testing.assert_allclose(
                    relative_ribbon_defect(
                        flux, row, geometry, field, original_endpoints["boundaries"]
                    ),
                    complete["relative_electric_defect"],
                    atol=2e-13,
                    rtol=1e-8,
                )
                probes.append(
                    dict(
                        **{key: row[key] for key in ("region", "angle", "longitude", "leg")},
                        source_order=complete["source_order"],
                        relative_electric_defect=relative_ribbon_defect(
                            flux, row, geometry, field, b["boundaries"]
                        ).tolist(),
                    )
                )
            results.append(
                dict(
                    native_degree=degrees[0],
                    closed_degree=degrees[1],
                    cap_degree=degrees[2],
                    history=str(path),
                    history_sha256=digest,
                    independent_energy_record=str(energy_path),
                    evolved_coordinates=coordinates,
                    distance_to_finest=distances,
                    lower_faraday_finite_current_max=max(
                        row["relative_faraday_with_finite_current"] for row in direct_normal
                    ),
                    lower_faraday_full_current_max=max(
                        row["relative_faraday"][finest] for row in direct_normal
                    ),
                    lower_faraday_full_current=direct_normal,
                    upper_faraday_max=max(row["relative_dynamic_rate_norm"] for row in upper),
                    lower_normal_source_order=source_order,
                    ribbon_order=r["ribbon_order"],
                    endpoint_source_order=b["options"]["source_order"],
                    ribbon_probes=probes,
                    current_continuity_max=max(
                        max(row["current_continuity_state_and_rate"]) for row in b["boundaries"]
                    ),
                    power_balance_with_assembled_energy=max(
                        max(row["relative_balance_with_assembled_energy"])
                        for row in b["boundary_work"]
                    ),
                )
            )
            provenance.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    endpoint_refinement = None
    if args.endpoint_refinement is not None:
        refined = matched_record(args.endpoint_refinement, digest, times)
        probes = []
        for coarse, fine in zip(b["boundaries"], refined["boundaries"], strict=True):
            identity = ("region", "angle", "longitude", "leg", "lower", "degree")
            if any(coarse[key] != fine[key] for key in identity):
                raise ValueError("Endpoint refinement must use the same probes.")
            normal_rate = np.asarray(coarse["normal_rate"])
            if coarse["lower"]:
                normal_rate = np.asarray(
                    next(
                        row["finest_rate"]
                        for row in direct_normal
                        if all(row[key] == coarse[key] for key in identity[:4])
                    )
                )
            scale = np.linalg.norm(normal_rate[1:])
            E0, E1 = (np.asarray(row["electric"]) for row in (coarse, fine))
            curl0, curl1 = (np.asarray(row["electric_curl"]) for row in (coarse, fine))
            probes.append(
                dict(
                    **{key: coarse[key] for key in identity},
                    relative_electric_change=(
                        np.linalg.norm(E1 - E0, axis=1) / np.linalg.norm(E1, axis=1)
                    ).tolist(),
                    relative_curl_change=float(np.linalg.norm((curl1 - curl0)[1:]) / scale),
                    refined_relative_faraday=float(
                        np.linalg.norm((normal_rate + curl1)[1:]) / scale
                    ),
                    refined_current_continuity=fine["current_continuity_state_and_rate"],
                )
            )
        endpoint_refinement = dict(
            history_sha256=digest,
            source_orders=[b["options"]["source_order"], refined["options"]["source_order"]],
            probes=probes,
        )
        provenance[str(args.endpoint_refinement)] = hashlib.sha256(
            args.endpoint_refinement.read_bytes()
        ).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                times=times.tolist(),
                results=results,
                endpoint_refinement=endpoint_refinement,
                limitations=[
                    "Fixed-2020 IGRF benchmark, not production or MAGE validation.",
                    "Local probes are not a uniform norm or interface-limit certificate.",
                    "The power column uses assembled energy; matching independent energy reports are linked separately.",
                    "Lower potential, lower current-normal and toroidal fields are direct integrals; upper/current ribbon poloidal tails remain finite.",
                    "Regional potentials, Fourier orders, loads and source quadrature are held fixed.",
                ],
                provenance=provenance,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
