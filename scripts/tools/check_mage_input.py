"""Audit the native input approximation independently of any gap solve.

Compare fitted E and E-Zg, not just voltage values. The E reference
is the derivative of the mapped, interpolated ReMIX potential, NOT
a measured GAMERA edge EMF. Its interpolation and zero-extension edges
are part of that reference. No magnetic state is evolved or refitted.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import backend_context
from kompe.spherical_coordinates import cartesian_to_spherical, ecef_to_enu
from scripts.tools.check_mage_gap import surface_rms
from scripts.tools.check_mage_impedance import fit_reference, reference_fields

from pynamit.simulation.electrodynamics.alfven import (
    alfven_impedance_operator,
    dipole_boundary_voltage_embedding,
)
from pynamit.workflows.mage.gamera import GameraBoundaryReader
from pynamit.workflows.mage.remix import _RemixRadialCurrentReader, read_remix_boundary


def potential_electric_field(potential, grid, radius, *, step):
    """Differentiate a sampled voltage, off axes, in radians and metres.

    This centered diagnostic is not an evolution operator. Halve step
    independently: interpolation slope changes are not differentiable
    interfaces, and a potential jump would have a distributional field
    not represented by these samples. Keep that distinction explicit.
    """
    if not (0 < step < np.pi / 2) or np.any(
        (np.deg2rad(grid.theta) <= step) | (np.deg2rad(grid.theta) >= np.pi - step)
    ):
        raise ValueError("Use a positive angular step and off-axis probes.")
    h = np.rad2deg(step)
    theta = (potential(grid.theta + h, grid.phi) - potential(grid.theta - h, grid.phi)) / (
        2 * step
    )
    phi = (potential(grid.theta, grid.phi + h) - potential(grid.theta, grid.phi - h)) / (2 * step)
    return -np.stack((theta, phi / np.sin(np.deg2rad(grid.theta))[:, None])) / radius


def main(argv=None):
    """Compare the declared native input fit at fixed source times."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path, help="Prepared input JSON with native provenance.")
    parser.add_argument("--degrees", type=int, nargs="+", default=[20, 32, 48])
    parser.add_argument(
        "--longitude-order",
        type=int,
        help="Fit sensitivity only; default retains the saved order.",
    )
    parser.add_argument("--derivative-step", type=float, default=1e-4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    prepared = json.loads(args.prepared.read_text())
    native = prepared["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    order = prepared["input_order"] if args.longitude_order is None else args.longitude_order
    if order < 0:
        parser.error("Longitude order must be nonnegative.")
    if min(args.degrees) < max(2, order):
        parser.error("Retain every input longitude order and at least degree two.")
    directory = Path(native["directory"])
    with GameraBoundaryReader(directory, radial_indices=(0, 1)) as reader:
        _, theta, phi = cartesian_to_spherical(reader.radial_face_position_m[:, 0, 0])
        grid = SphericalGrid(
            theta=theta, phi=phi, area_weights=reader.radial_face_solid_angle[0, 0]
        )
        magnetic = []
        for step in native["steps"]:
            cartesian = reader.reconstruct_inner_magnetic_field(step, radial_order=1)
            enu = np.moveaxis(ecef_to_enu(np.moveaxis(cartesian, 0, -1), 90 - theta, phi), -1, 0)
            magnetic.append(np.stack((enu[2], -enu[1], enu[0])).reshape(3, -1))
        magnetic = np.stack(magnetic, axis=-1)

    def mapped(theta, phi):
        return read_remix_boundary(
            directory / "msphere.mix.h5",
            native["steps"],
            theta,
            phi,
            ionosphere_radius=a,
            boundary_radius=R,
            fields=("potential",),
        )

    source = mapped(grid.theta, grid.phi)
    if not np.array_equal(source["time_seconds"], native["time_seconds"]):
        raise ValueError("Native clocks differ from the fixed prepared input.")

    def potential(theta, phi):
        return mapped(theta, phi)["potential"]

    E = potential_electric_field(potential, grid, R, step=args.derivative_step)
    E_fine = potential_electric_field(potential, grid, R, step=args.derivative_step / 2)
    t = np.deg2rad(grid.theta)
    B0 = M / R**3 * np.stack((2 * np.cos(t), np.sin(t), np.zeros_like(t)))
    Z = alfven_impedance_operator(
        B0,
        native["load_mass_density_kg_m3"],
        np.broadcast_to([[1], [0], [0]], B0.shape),
        boris_speed=native["boris_speed_m_s"],
    )
    g = np.stack((np.zeros_like(magnetic[0]), magnetic[2], -magnetic[1])) / MU0
    drive = E_fine - Z(g)[1:]
    covered = source["potential_coverage"]
    regions = {
        "global": np.ones(grid.size, dtype=bool),
        "covered": covered,
        "zero_extended": ~covered,
    }

    def rms_regions(values):
        return {
            name: surface_rms(values[:, mask], grid.area_weights[mask]).tolist()
            if np.any(mask)
            else None
            for name, mask in regions.items()
        }

    edge = {}
    with _RemixRadialCurrentReader(directory / "msphere.mix.h5") as reader:
        edge_latitude = reader.equatorward_sm_latitude
        for hemisphere in ("NORTH", "SOUTH"):
            interpolator = reader._interpolators[hemisphere]
            row = interpolator._latitude_order[np.argmin(abs(interpolator._latitude))]
            rings = np.stack(
                [
                    np.asarray(reader._history(step)[0]["Potential " + hemisphere])[row] * 1000
                    for step in native["steps"]
                ],
                axis=-1,
            )
            edge[hemisphere] = dict(
                rms_voltage_jump_to_zero_V=np.sqrt(np.mean(rings**2, axis=0)).tolist(),
                max_abs_voltage_jump_to_zero_V=abs(rings).max(axis=0).tolist(),
            )
    edge_sine = np.cos(np.deg2rad(edge_latitude)) * np.sqrt(R / a)
    report = dict(
        completed=False,
        native=native,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        prepared_sha256=hashlib.sha256(args.prepared.with_suffix(".npz").read_bytes()).hexdigest(),
        scope="Input approximation only; no state solve or gap validation. E proxy is a derivative of mapped ReMIX voltage, not native edge EMF.",
        longitude_order=order,
        time_seconds=source["time_seconds"].tolist(),
        coverage=dict(
            zero_extended_area_fraction=float(
                grid.area_weights @ ~covered / np.sum(grid.area_weights)
            ),
            equatorward_ionosphere_latitude_deg=edge_latitude,
            upper_coverage_edge_colatitude_deg=float(np.rad2deg(np.arcsin(edge_sine)))
            if edge_sine < 1
            else None,
            boundary_ring=edge,
        ),
        derivative=dict(
            steps_rad=[args.derivative_step, args.derivative_step / 2],
            E_proxy_rms_V_m=rms_regions(E_fine),
            step_difference_rms_V_m=rms_regions(E_fine - E),
        ),
        native_affine_drive_rms_V_m=rms_regions(drive),
        time_convention="Zero-order-held affine drive at original irregular knots. The final saved sample bounds the last interval; it does not replace its left limit. No claim about unresolved sub-cadence driving.",
        fits=[],
    )
    for degree in args.degrees:
        basis = SHBasis(degree, order)
        fitted = fit_reference(basis, grid, source["potential"], {"linear": magnetic})
        Ef, Bf = reference_fields(fitted, grid, R, "linear")
        fitted_drive = Ef[1:] - Z(np.stack((np.zeros_like(Bf[0]), Bf[2], -Bf[1])) / MU0)[1:]
        # A second admissible fit minimizes the field actually used by
        # the boundary, at the SAME bandlimit. It is an explicit input
        # alternative, not a change to the saved forcing or model.
        embedding = dipole_boundary_voltage_embedding(basis)
        gradient = -(basis.surface_gradient_operator(grid) @ embedding).to_matrix() / R
        weighted_gradient = gradient.T * np.tile(grid.area_weights, 2)
        field_coordinates = np.linalg.solve(
            weighted_gradient @ gradient, weighted_gradient @ E_fine.reshape(2 * grid.size, -1)
        )
        Eg = (gradient @ field_coordinates).reshape(E_fine.shape)
        gradient_drive = fitted_drive + Eg - Ef[1:]
        # A diagnostic nonconforming fit isolates the effect of the
        # grazing constraint. It is NOT proposed as an admissible drive.
        design = np.column_stack((np.ones(grid.size), basis.scalar_evaluation_array(grid)))
        weighted = design.T * grid.area_weights
        unconstrained = np.linalg.solve(weighted @ design, weighted @ source["potential"])
        Eu = -basis.surface_gradient_operator(grid)(unconstrained[1:]) / R
        equator = SphericalGrid(
            theta=np.full(2 * order + 1, 90.0),
            phi=np.arange(2 * order + 1) * 360 / (2 * order + 1),
        )
        constraint = -basis.surface_gradient_operator(equator)(fitted["voltage"])[0] / R
        free_constraint = -basis.surface_gradient_operator(equator)(unconstrained[1:])[0] / R
        result = dict(
            degree=degree,
            voltage_and_magnetic_fit=fitted["diagnostics"],
            E_fit_rms_V_m=rms_regions(Ef[1:]),
            E_error_vs_proxy_rms_V_m=rms_regions(Ef[1:] - E_fine),
            affine_drive_error_rms_V_m=rms_regions(fitted_drive - drive),
            gradient_fit_E_error_rms_V_m=rms_regions(Eg - E_fine),
            gradient_fit_affine_drive_error_rms_V_m=rms_regions(gradient_drive - drive),
            gradient_fit_meaning="Same finite-ideal voltage space and unchanged magnetic fit; area least squares of the potential-derivative E proxy instead of voltage. Alternative input only, not used by any saved history.",
            grazing_constraint_E_change_rms_V_m=rms_regions(Ef[1:] - Eu),
            constrained_equator_E_theta_max_V_m=abs(constraint).max(axis=0).tolist(),
            unconstrained_equator_E_theta_rms_V_m=np.sqrt(
                np.mean(free_constraint**2, axis=0)
            ).tolist(),
            successive_input_drive_jump_rms_V_m=rms_regions(np.diff(fitted_drive, axis=-1)),
        )
        if degree == prepared["input_degree"] and order == prepared["input_order"]:
            with np.load(args.prepared.with_suffix(".npz")) as saved:
                result["saved_voltage_max_difference_V"] = float(
                    abs(fitted["voltage"] - saved["input/voltage_coefficients"]).max()
                )
                result["saved_magnetic_max_coefficient_difference_T"] = float(
                    abs(
                        fitted["magnetic"]["linear"]
                        - saved["input/tangential_magnetic_coefficients/linear"]
                    ).max()
                )
        report["fits"].append(result)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print("Audited input degree", degree, flush=True)
    report["completed"] = True
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with backend_context("numpy"):
        main()
