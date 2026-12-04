"""Boundary voltages and changing flux through complete IGRF ribbons.

With E.B0=0, the two field-line sides have zero voltage. For a ribbon
oriented from its start boundary to its end boundary,

    voltage_end - voltage_start + integral_ribbon db/dt.dS = 0.

Use direct boundary laws for both voltages and saved ODE rates for
the magnetic term. Include both potential fields and all transported
FAC/sheet sources, not merely the FAC part of the magnetic rate.
Closed ribbons join the two ionospheres through their common apex;
cap ribbons join the upper sphere to one ionosphere.

This first observer uses finite harmonic magnetic reconstruction.
Refine its cutoff independently of ribbon quadrature, on ONE history.
Agreement is not a bound on its omitted tail, nor does it validate
interface-crossing ribbons. The physical trial is never re-fitted.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.spectral_energy import potential_modes
from kompe import SHBasis
from patch_grid import patch_grid, potential_knots
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_reconstruction import magnetic_field_coefficients
from scripts.tools.check_igrf_currents import OUTER
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import drive_amplitude
from scripts.tools.check_igrf_source_solve import spherical_arrays
from sources import boundary_values
from steady_check import igrf_snapshot, read_steady, tube_jacobian
from steady_ribbon_checks import upper_geometry


def coordinate_tangent(table, tangent):
    """Recover signed chart line weights from a boundary tangent."""
    J = table["surface_jacobian"]
    return np.linalg.solve(
        np.einsum("pic,pjc->pij", J, J), np.einsum("pic,pc->pi", J, tangent)[..., None]
    )[..., 0]


def ribbon_surface(chart, labels, line_weights, leg, *, order):
    """Area X_s cross X_q, from apex/upper (s=0) to lower (s=1).

    line_weights already contains the signed path quadrature measure.
    The along-line rule is independent and omits both endpoints.
    """
    z, w = roots_legendre(order)
    samples = np.broadcast_to(labels[:, None], (len(labels), order, 3)).copy()
    samples[..., 2] = (z + 1) / 2
    points, J = tube_jacobian(chart, samples.reshape(-1, 3))
    J = J[:, :, leg].reshape(len(labels), order, 3, 3)
    path_tangent = np.einsum("pqic,pi->pqc", J[:, :, :2], line_weights)
    area = np.cross(J[:, :, 2], path_tangent) * w[None, :, None] / 2
    return points[:, leg], area.reshape(-1, 3)


def magnetic_flux_rate(points, area, current, chi, upper, *, green_order, batch_size=16):
    """Field integral independent of H and boundary electric data."""
    basis = current["basis"]
    result = np.zeros(chi.shape[-1])
    for first in range(0, len(points), batch_size):
        x, dS = points[first : first + batch_size], area[first : first + batch_size]
        radius, normal, Y, G = spherical_arrays(x, basis)
        b = magnetic_field_coefficients(current, radius, quadrature_order=green_order)
        b += np.stack([potential_modes(basis.n, r, chi, upper) for r in radius])
        radial = np.einsum("pk,pkt->pt", Y, b[:, 0])
        field = normal[..., None] * radial[:, None]
        field += np.einsum("pck,pkt->pct", G, b[:, 1])
        field += np.einsum("pck,pkt->pct", np.cross(normal[..., None], G, axis=1), b[:, 2])
        result += np.einsum("pc,pct->t", dS, field)
    return result


def ribbon_balance(start, end, flux_rate):
    """Endpoint orientation and normalization, retaining every time."""
    voltages, scales = [], []
    for table, tangent, E in (start, end):
        n = table["points"] / np.linalg.norm(table["points"], axis=1)[:, None]
        horizontal = E - n[..., None] * np.einsum("pc,pct->pt", n, E)[:, None]
        ds = np.linalg.norm(tangent, axis=1)
        voltages.append(np.einsum("pc,pct->t", tangent, E))
        scales.append(np.sqrt(ds.sum() * np.einsum("pct,pct,p->t", horizontal, horizontal, ds)))
    defect = voltages[1] - voltages[0] + flux_rate
    scale = np.maximum(np.maximum(*scales), abs(flux_rate))
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    return dict(
        start_voltage_V=(voltages[0] * unit).tolist(),
        end_voltage_V=(voltages[1] * unit).tolist(),
        magnetic_flux_rate_V=(flux_rate * unit).tolist(),
        defect_V=(defect * unit).tolist(),
        normalization_V=(scale * unit).tolist(),
        relative_defect=[float(d / s) if s else None for d, s in zip(defect, scale, strict=True)],
    )


def main():
    """Check non-crossing ribbons with independent refinements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", default=[64, 96])
    parser.add_argument("--orders", type=int, nargs="+", default=[12, 24])
    parser.add_argument("--source-order", type=int, default=32)
    parser.add_argument("--green-order", type=int, default=112)
    parser.add_argument("--longitudes", type=float, nargs="+", default=[0.7, 4.6])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or min(args.orders) < 2 or min(args.degrees) < 1:
        parser.error("Use a fresh output and positive degrees/orders >= 2.")
    started = perf_counter()
    history = json.loads(args.history.with_suffix(".json").read_text())
    reference, energy_path = (Path(history["options"][k]) for k in ("reference", "energy"))
    h, geometry, parent = read_steady(reference)
    if parent["sha256"] != history["reference_sha256"]:
        parser.error("History and boundary trial differ.")
    paths = [args.history, reference, energy_path]
    provenance = {}
    for path in paths:
        expected = history["sha256"] if path == args.history else history["provenance"][str(path)]
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                parser.error(f"Changed history input: {path}")
        provenance[str(path)] = expected
        provenance[str(path.with_suffix(".json"))] = hashlib.sha256(
            path.with_suffix(".json").read_bytes()
        ).hexdigest()
    with np.load(args.history) as saved:
        states, rates, times = saved["state"], saved["rate"], saved["times"]
    energy_report = json.loads(energy_path.with_suffix(".json").read_text())
    with np.load(energy_path) as saved:
        available = int(saved["energy_degree"])
        if max(args.degrees) > available:
            parser.error("A higher observer cutoff needs additional source moments first.")
        ell = np.asarray(SHBasis(available, available).n)
        chi, upper = saved["lower_jump"] @ rates.T, saved["upper_trace"] @ rates.T
        nc = saved["current_normal"].shape[-1]
    current_path = Path(energy_report["options"]["current_energy"])
    with current_path.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != energy_report["provenance"][str(current_path)]
        ):
            parser.error("Changed current-energy preparation.")
    current_report = json.loads(current_path.with_suffix(".json").read_text())
    if current_report["reference_sha256"] != parent["sha256"]:
        parser.error("Current moments belong to a different trial.")
    covered, bands = np.zeros(len(ell), dtype=bool), []
    for name in current_report["options"]["sources"]:
        path = Path(name)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != current_report["provenance"][name]:
            parser.error(f"Changed volume-current source: {name}")
        provenance[name] = digest
        with np.load(path) as data:
            low, high = int(data["min_degree"]), int(data["degree"])
            selected = (ell >= low) & (ell <= high)
            if not np.any(selected):
                continue
            if np.any(covered[selected]):
                parser.error("Current harmonic bands overlap.")
            values = data["coefficients"] @ rates[:, -nc:].T
            source_degree = np.asarray(SHBasis(high, high, min_degree=low).n)
            bands.append((selected, values[:, :, source_degree <= available]))
            covered[selected] = True
    if not np.all(covered):
        parser.error("The magnetic observer has missing current harmonics.")
    coefficients = np.zeros((max(len(v) for _, v in bands), 3, len(ell), len(times)))
    for selected, values in bands:
        coefficients[: len(values), :, selected] = values
    field, drive, rows = igrf_snapshot(), drive_amplitude(times), []
    knots = potential_knots(h)
    for order in args.orders:
        for longitude in args.longitudes:
            for region, offsets in (("closed", [-0.075, -0.0125]), ("cap", [0.025, 0.075])):
                ends, surfaces = [], []
                for leg in (0, 1):
                    table, tangent, _, _ = patch_grid(
                        geometry,
                        leg,
                        OUTER + np.asarray(offsets),
                        (longitude, longitude + 0.1),
                        knots,
                        order=order,
                    )
                    active = table["labels"][:, 1] == longitude
                    table, tangent = {k: v[active] for k, v in table.items()}, tangent[active]
                    _, E, _ = boundary_values(
                        h,
                        geometry,
                        field,
                        table,
                        lower=True,
                        source_order=args.source_order,
                        cap_m=int(h["cap_longitude_degree"]),
                        amplitudes=states.T,
                        drive_scale=drive,
                    )
                    weights = coordinate_tangent(table, tangent)
                    ends.append((table, tangent, E))
                    surfaces.append(
                        ribbon_surface(
                            geometry[region], table["labels"], weights, leg, order=order
                        )
                    )
                starts = [ends[0]] if region == "closed" else []
                if region == "cap":
                    for table, tangent, _ in ends:
                        top = upper_geometry(geometry, table)
                        dl = np.einsum(
                            "pic,pi->pc",
                            top["surface_jacobian"],
                            coordinate_tangent(table, tangent),
                        )
                        _, E, _ = boundary_values(
                            h,
                            geometry,
                            field,
                            top,
                            lower=False,
                            source_order=args.source_order,
                            cap_m=int(h["cap_longitude_degree"]),
                            amplitudes=states.T,
                            drive_scale=drive,
                        )
                        starts.append((top, dl, E))
                for degree in args.degrees:
                    selected = ell <= degree
                    current = dict(
                        basis=SHBasis(degree, degree, legendre_method="scipy"),
                        coefficients=coefficients[:, :, selected],
                        source="independent-segments",
                        current_field="free",
                    )
                    flux = [
                        magnetic_flux_rate(
                            x,
                            dS,
                            current,
                            chi[selected],
                            upper[selected],
                            green_order=args.green_order,
                        )
                        for x, dS in surfaces
                    ]
                    cases = (
                        [(None, starts[0], ends[1], flux[1] - flux[0])]
                        if region == "closed"
                        else [(leg, starts[leg], ends[leg], flux[leg]) for leg in (0, 1)]
                    )
                    for leg, start, end, rate in cases:
                        rows.append(
                            dict(
                                region=region,
                                leg=leg,
                                longitude=longitude,
                                order=order,
                                degree=degree,
                                **ribbon_balance(start, end, rate),
                            )
                        )
                    print(
                        "Ribbon",
                        region,
                        longitude,
                        order,
                        degree,
                        "seconds",
                        round(perf_counter() - started, 1),
                        flush=True,
                    )
    for path in (
        Path(__file__),
        Path(parent["geometry"]),
        current_path.with_suffix(".json"),
        Path(boundary_values.__code__.co_filename),
        Path(magnetic_field_coefficients.__code__.co_filename),
        Path(potential_modes.__code__.co_filename),
        Path(tube_jacobian.__code__.co_filename),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=True,
        history_sha256=history["sha256"],
        times=times.tolist(),
        rows=rows,
        magnetic_observer="finite harmonics, including potentials, FACs and sheets",
        interface_crossing_ribbons=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        provenance=provenance,
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
