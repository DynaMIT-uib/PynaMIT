"""Audit inductive mapping on actual IGRF field lines.

The fixed IGRF background is evaluated with global SH through degree 13.
Write B0=sum(B_n)=-grad(sum(V_n)). Two independent manufactured rates
and particular electric fields are

  bdot_current = sum(x cross B_n/n), E*_current = -x sum(V_n/n),
  bdot_potential = c,                 E*_potential = -c cross x/2.

They satisfy div(bdot)=0, curl(bdot_current)=B0, and curl(E*)=-bdot.
Along each background field line integrate dPhi=E*.dx; then
E=E*-grad(Phi) is ideal and retains the SAME curl. Neighbouring traces
differentiate Phi independently of the magnetic ribbon integral.
This checks the existing mapping operators in realistic geometry,
including changing potential and current-carrying fields. It does not
solve the unforced ionospheric/Alfven closure or certify MAGE evolution.

This CPU diagnostic uses x in IGRF reference radii (6371.2 km), B in
30 microtesla, time in seconds, and E in their product per second.
The current mode has constant alpha; neither field-line sectors nor
an approximate apex-coordinate mapping enter this check.
"""

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import ppigrf
from kompe import SHBasis, SphericalGrid
from kompe.math import backend_context
from scipy.integrate import solve_ivp
from scipy.special import roots_legendre

from pynamit.simulation.electrodynamics.field_line_induction import ribbon_electric_field_operators


def igrf_coefficients():
    """Return the degree-13 2020 SH basis and coefficients in 30 µT.

    The reference radius is 6371.2 km; all longitude orders are kept.
    This fixed provider snapshot is shared by the independent audits.
    """
    g, h = ppigrf.ppigrf.read_shc()
    date = dt.datetime(2020, 1, 1)
    g, h = g.loc[date], h.loc[date]
    basis = SHBasis(13, 13, legendre_method="scipy")
    coefficients = (
        np.array(
            [g[pair] for pair in basis.cosine_index_pairs]
            + [h[pair] for pair in basis.sine_index_pairs]
        )
        / 30000
    )
    return basis, coefficients


def igrf_snapshot():
    """Prepare the 2020 IGRF snapshot and independent analytic rates.

    The evaluator takes Cartesian (...,3) coordinates in reference
    radii and returns B0 (...,3), bdot and E* (...,3,2).
    """
    basis, coefficients = igrf_coefficients()
    degrees = np.asarray(basis.n)
    coefficients = np.stack((coefficients, coefficients / degrees), axis=1)
    uniform = np.array([0.2, -0.15, 0.3])

    def evaluate(position):
        shape = np.shape(position)[:-1]
        x = np.asarray(position).reshape(-1, 3)
        if len(x) > 4096:
            # Keep the degree-13 basis arrays and its grid cache bounded
            # on large Green quadratures. Each batch retains the same
            # vectorized field equations; no geometry is resampled.
            batches = [evaluate(x[start : start + 4096]) for start in range(0, len(x), 4096)]
            return tuple(
                np.concatenate(parts).reshape(*shape, *parts[0].shape[1:])
                for parts in zip(*batches, strict=True)
            )
        radius = np.linalg.norm(x, axis=1)
        er = x / radius[:, None]
        theta, phi = np.arccos(er[:, 2]), np.arctan2(x[:, 1], x[:, 0])
        et = np.stack(
            (np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)), axis=1
        )
        ep = np.stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)), axis=1)
        frame = np.stack((er, et, ep), axis=-1)
        grid = SphericalGrid(theta=np.rad2deg(theta), phi=np.rad2deg(phi))
        gradient = np.asarray(basis.surface_gradient_array(grid, persist=False))
        Y = np.asarray(basis.scalar_evaluation_array(grid, persist=False))
        radial = radius[:, None] ** (-degrees - 2)
        Br = (Y * radial * (degrees + 1)) @ coefficients
        Bt = -np.einsum("cpk,pk,km->pcm", gradient, radial, coefficients)
        B = np.einsum("pcd,pdm->pcm", frame, np.concatenate((Br[:, None], Bt), axis=1))
        potential = (Y * radial * radius[:, None]) @ coefficients[:, 1]
        rate = np.stack((np.cross(x, B[..., 1]), np.broadcast_to(uniform, x.shape)), axis=-1)
        electric = np.stack((-x * potential[:, None], -np.cross(uniform, x) / 2), axis=-1)
        return (
            B[..., 0].reshape(*shape, 3),
            rate.reshape(*shape, 3, 2),
            electric.reshape(*shape, 3, 2),
        )

    return evaluate


def trace_to_boundary(field, angles, *, inner_radius, outer_radius, rtol):
    """Trace x and the scalar line integrals to the next boundary.

    angles are geographic launch colatitude/longitude in radians.
    Arc length is the integration variable; no division by Br occurs,
    so closed lines pass through their apex normally. The two Phi
    values start at zero on the inner sphere.
    """
    theta, phi = angles
    start = inner_radius * np.array(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    )
    sign = np.sign(field(start)[0] @ start)

    def rhs(_length, state):
        B, _, electric = field(state[:3])
        tangent = sign * B / np.linalg.norm(B)
        return np.r_[tangent, tangent @ electric]

    def inner(_length, state):
        return np.linalg.norm(state[:3]) - inner_radius

    def outer(_length, state):
        return np.linalg.norm(state[:3]) - outer_radius

    inner.direction, outer.direction = -1, 1
    inner.terminal = outer.terminal = True
    solution = solve_ivp(
        rhs,
        (0, 20),
        np.r_[start, 0, 0],
        method="DOP853",
        rtol=rtol,
        atol=rtol / 20,
        dense_output=True,
        events=(inner, outer),
    )
    if not solution.success or not any(event.size for event in solution.t_events):
        raise RuntimeError("The field line did not reach a boundary: " + solution.message)
    endpoint = "ionosphere" if solution.t_events[0].size else "upper"
    return solution.sol, solution.t[-1], endpoint, sign


def mapping_check_data(field, latitude, longitude, *, step=5e-4, order=32, rtol=2e-12):
    """Construct independent E and ribbon geometry on one curved tube.

    Derivatives of neighbouring traces hold normalized path length
    fixed; their endpoints remain on the same physical boundary.
    Both angle labels are in radians. Coordinates/components are
    Cartesian geographic, NOT magnetic longitude or dipole labels.
    """
    angles = np.deg2rad([90 - latitude, longitude])
    options = dict(inner_radius=6500 / 6371.2, outer_radius=1.5, rtol=rtol)
    trajectory, length, endpoint, sign = trace_to_boundary(field, angles, **options)
    nodes, weights = roots_legendre(order)
    fractions = np.r_[0, (nodes + 1) / 2, 1]
    values = trajectory(length * fractions).T
    derivatives = []
    for axis in range(2):
        offset = np.eye(2)[axis] * step
        neighbours = [
            trace_to_boundary(field, angles + side * offset, **options) for side in (-1, 1)
        ]
        if any(result[2] != endpoint for result in neighbours):
            raise ValueError("The neighbouring traces cross a connectivity boundary.")
        minus, plus = (curve(distance * fractions).T for curve, distance, _, _ in neighbours)
        derivatives.append((plus - minus) / (2 * step))
    derivative = np.stack(derivatives)
    tangent_labels, potential_labels = derivative[..., :3], derivative[..., 3:]
    B, rate, electric_part = field(values[:, :3])
    tangent = sign * B / np.linalg.norm(B, axis=1)[:, None]
    area = np.cross(length * tangent[None, 1:-1], tangent_labels[:, 1:-1])
    ends = [0, -1]
    tangents = tangent_labels[:, ends].transpose(1, 0, 2)
    frame = np.concatenate((tangents.transpose(0, 2, 1), tangent[ends, :, None]), axis=-1)
    gradients = np.linalg.inv(frame)[:, :2]
    covectors = np.einsum("eac,ecm->eam", tangents, electric_part[ends]) - potential_labels[
        :, ends
    ].transpose(1, 0, 2)
    electric = np.einsum("eac,eam->ecm", gradients, covectors)
    return {
        "ribbon": {
            "area_weights": area.transpose(0, 2, 1)[:, :, None] * (weights / 2),
            "endpoint_tangents": tangents[..., None],
            "endpoint_gradients": gradients[..., None],
        },
        "magnetic_rate": rate[1:-1].transpose(1, 0, 2),
        "electric": electric[:, :, None],
        "main_field": B[ends],
        "positions": values[:, :3],
        "endpoint": endpoint,
        "length": length,
    }


def main():
    """Refine transverse derivatives on cap and conjugate IGRF lines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quadrature-order", type=int, default=32)
    parser.add_argument("--trace-rtol", type=float, default=2e-12)
    args = parser.parse_args()
    results = []
    with backend_context("numpy"):
        field = igrf_snapshot()
        for latitude in (60, 20, -20, -60):
            for longitude in (0, 90, 210):
                errors = []
                for step in (1e-3, 5e-4, 2.5e-4):
                    data = mapping_check_data(
                        field,
                        latitude,
                        longitude,
                        step=step,
                        order=args.quadrature_order,
                        rtol=args.trace_rtol,
                    )
                    transport, induction = ribbon_electric_field_operators(data["ribbon"])
                    mapped = transport(data["electric"][0]) + induction(data["magnetic_rate"])
                    error = np.linalg.norm(
                        mapped - data["electric"][1], axis=(0, 1)
                    ) / np.linalg.norm(data["electric"][1], axis=(0, 1))
                    errors.append(error.tolist())
                result = dict(
                    latitude_deg=latitude,
                    longitude_deg=longitude,
                    endpoint=data["endpoint"],
                    length_RE=data["length"],
                    steps_rad=[1e-3, 5e-4, 2.5e-4],
                    relative_error=errors,
                )
                results.append(result)
                print(json.dumps(result), flush=True)
    args.output.write_text(
        json.dumps(
            {
                "background": "2020 IGRF, degree/order 13, geographic Cartesian",
                "reference_radius_m": 6371200,
                "magnetic_scale_T": 3e-5,
                "quadrature_order": args.quadrature_order,
                "trace_rtol": args.trace_rtol,
                "rate_columns": ["field_aligned_current", "potential"],
                "cases": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
