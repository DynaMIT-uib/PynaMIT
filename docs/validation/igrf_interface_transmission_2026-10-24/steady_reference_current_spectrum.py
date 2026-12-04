"""Measure the independent steady current's grazing and sheet bandwidth.

Divide the coordinate current divergence by the conserved unit-FAC
flux before Fourier analysis. This removes geometry-induced harmonics.
Compare decreasing distances and derivative steps; this is an observer,
not a change to the current trial or a claim of full validation.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from grazing_geometry import grazing_endpoint_map
from lower_work_fields import digest
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_sheet_geometry
from steady_check import OUTER, igrf_snapshot, read_steady
from steady_reference_comparison import reference_fields
from steady_voltage import endpoint_table, read_reference, voltage


def spectrum(values, retained_order):
    """RMS of resolved Fourier modes, with the constant counted once."""
    coefficients = np.fft.rfft(values) / len(values)
    power = 2 * abs(coefficients) ** 2
    power[0] /= 2
    if len(values) % 2 == 0:
        power[-1] /= 2
    return dict(
        rms=float(np.sqrt(power.sum())),
        omitted_rms=float(np.sqrt(power[retained_order + 1 :].sum())),
        mode_rms=np.sqrt(power).tolist(),
    )


def surface_current_flux(field, geometry, reference, mapper, region, leg, a, v, *, lower):
    """Contravariant current density sqrt(g) g^ij J_j.K on a sphere."""
    a, v = np.broadcast_arrays(a, v)
    labels = np.column_stack((a.ravel(), v.ravel(), np.full(a.size, lower)))
    table = endpoint_table(geometry, region, leg, labels, endpoint_map=mapper)
    x, J = table["points"], table["surface_jacobian"]
    n = x / np.linalg.norm(x, axis=1)[:, None]
    B = field(x)[0]
    E = reference_fields(table, [reference])[1][..., 0]
    E -= n * (np.einsum("pc,pc->p", B, E) / np.einsum("pc,pc->p", B, n))[:, None]
    E -= voltage.benchmark_drive(field, table, geometry, lower=lower)
    K = voltage.boundary_current(field, x, E[..., None], lower=lower)[..., 0]
    area = np.linalg.norm(np.cross(J[:, 0], J[:, 1]), axis=1)
    return area[:, None] * np.linalg.solve(J @ J.transpose(0, 2, 1), (J @ K[..., None]))[..., 0]


def main():
    """Separate geometry harmonics from missing physical trace modes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--voltage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve completed evidence; use a fresh output.")
    h, geometry, parent = read_steady(args.steady)
    evaluation = json.loads(args.voltage.read_text())["options"]["geometry_evaluation"]
    if evaluation not in ("constrained", "polynomial"):
        parser.error("Use a polynomial or exact-tangency reference on the saved geometry.")
    reference = read_reference(
        args.voltage, parent["provenance"][parent["geometry"]], geometry_evaluation=evaluation
    )
    field = igrf_snapshot()
    mapper = (
        grazing_endpoint_map(field, geometry) if evaluation == "constrained" else tube_jacobian
    )
    v = 2 * np.pi * np.arange(128) / 128
    interface_order = (h["coordinates"].shape[0] // 14 - 1) // 2
    width = 2 * int(h["current_longitude_degree"]) + 1
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    count = h["current_amplitudes"].shape[1]
    raw = h["current_amplitudes"] @ h["steady"][first : first + count]
    cap = raw[: 3 * (int(h["current_degree"]) + 1) * width].reshape(3, -1, width)[1:]
    residues = np.einsum("p,lpm->lm", (-1.0) ** np.arange(cap.shape[1]), cap)
    profiles = source_profile("sheet", np.full_like(v, OUTER), v, 0, (width - 1) // 2)
    sheet = tube_sheet_geometry(geometry["cap"])
    flux = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
    results = []
    for a in (0.02, 0.01, 0.005):
        for leg in (0, 1):
            for divisor in (4, 8) if a == 0.005 else (4,):
                derivatives = np.zeros(len(v))
                for axis, step in ((0, a / divisor), (1, 1e-4)):
                    for offset, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
                        F = surface_current_flux(
                            field,
                            geometry,
                            reference,
                            mapper,
                            "cap",
                            leg,
                            a + (offset * step if axis == 0 else 0),
                            v + (offset * step if axis == 1 else 0),
                            lower=False,
                        )
                        derivatives += weight * F[:, axis] / (12 * step)
                unit = (1 - 2 * leg) * current_flux_density(
                    geometry["cap"]["boundaries"][OUTER],
                    a,
                    v,
                    radial_degree=0,
                    longitude_degree=0,
                    cap_profile="grazing",
                )[:, 0]
                row = dict(
                    kind="cap",
                    angle=a,
                    leg=leg,
                    derivative_divisor=divisor,
                    reference=spectrum(derivatives / unit, interface_order),
                    saved_limit=spectrum(profiles @ residues[leg], interface_order),
                )
                results.append(row)
                print(json.dumps(row), flush=True)
            closed = surface_current_flux(
                field, geometry, reference, mapper, "closed", leg, np.pi / 2 - a, v, lower=True
            )
            cap_flux = surface_current_flux(
                field, geometry, reference, mapper, "cap", leg, a, v, lower=True
            )
            row = dict(
                kind="sheet",
                angle=a,
                leg=leg,
                reference=spectrum(
                    (closed[:, 0] - cap_flux[:, 0]) / ((1 - 2 * leg) * flux), interface_order
                ),
                saved=spectrum(
                    profiles @ raw[-2 * width :].reshape(2, width)[leg], interface_order
                ),
            )
            results.append(row)
            print(json.dumps(row), flush=True)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        results=results,
        steady_sha256=parent["sha256"],
        geometry_evaluation=evaluation,
        retained_interface_longitude_degree=interface_order,
        executed_source=Path(__file__).read_text(),
        provenance={
            str(p): digest(p)
            for p in (args.steady, args.voltage, args.voltage.with_suffix(".npz"), Path(__file__))
        },
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
