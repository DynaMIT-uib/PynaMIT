"""Continuous volume-current Green inverse without magnetic SH fitting.

This CPU reference integrates actual Cartesian current columns and
their radial continuation outside the shell. This is a source audit,
not a boundary-loaded model. Lengths and fields use the IGRF audit units
(mu0=1). The outside currents define a particular Green inverse; their
energy is NOT physical gap energy.

At an observation x, write y=x+s*omega. The Biot--Savart volume measure
cancels its integrable singularity exactly:

    b_volume(x) = integral dOmega ds omega cross j(x+s*omega)/(4*pi).

The intervals exclude the lower ball. No softening, omitted self-cell,
point wires, magnetic projection or new dynamical coordinates are used.
The current callable supplies the actual source, not a fitted magnetic
curl. Discontinuous/singular source profiles need their own quadrature
splits; this reference's unsplit rule is for smooth volume currents.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe.math import backend_context
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import radial_current_kernel
from scripts.tools.check_igrf_currents import INNER, OUTER


def ray_volume_rule(point, *, order, longitudes):
    """Source points and vector weights for the regular volume integral.

    Return (y,w), where sum(w cross j(y)) is the magnetic field. Both
    have axes (sample,Cartesian). Polar directions are aligned with x.
    The inner grazing cone is an explicit integration boundary; a square
    root substitution resolves the inner sphere's tangent intersections.
    """
    point = np.asarray(point, dtype=float)
    radius = np.linalg.norm(point)
    # A norm of a rotated sphere point can round to either side of its
    # exact radius. Recognize that floating-point boundary (four ulps),
    # without displacing the observation or softening any kernel.
    for boundary in (INNER, OUTER):
        if abs(radius - boundary) <= 4 * np.spacing(boundary):
            radius = boundary
    if not INNER <= radius <= OUTER:
        raise ValueError("Volume observations must be on or between the two spheres.")
    normal = point / radius
    e1 = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    nodes, weights = roots_legendre(order)
    z, wz = (nodes + 1) / 2, weights / 2
    phi = np.arange(longitudes) * 2 * np.pi / longitudes
    azimuth = np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2
    grazing = np.sqrt((radius - INNER) * (radius + INNER)) / radius
    samples, vector_weights = [], []
    for hits_inner in (False, True):
        if hits_inner:
            mu = -np.sqrt(grazing**2 + (1 - grazing**2) * z**2)
            angular_weight = wz * (1 - grazing**2) * z / (-mu)
        else:
            # At the upper sphere, outward rays contain no gap volume.
            end = 0.0 if radius == OUTER else 1.0
            mu = -grazing + (end + grazing) * z
            angular_weight = (end + grazing) * wz
        omega = mu[:, None, None] * normal + np.sqrt(1 - mu**2)[:, None, None] * azimuth
        outer_root = np.sqrt((OUTER - radius) * (OUTER + radius) + (radius * mu) ** 2)
        outer_end = outer_root - radius * mu
        # Rationalize the short forward interval near the upper sphere.
        forward = mu > 0
        outer_end[forward] = (
            (OUTER - radius) * (OUTER + radius) / (outer_root[forward] + radius * mu[forward])
        )
        if hits_inner:
            inner_root = INNER * z
            far = -radius * mu + inner_root
            near = (radius - INNER) * (radius + INNER) / far
            intervals = ((np.zeros_like(near), near), (far, outer_end))
        else:
            intervals = ((np.zeros_like(mu), outer_end),)
        for start, end in intervals:
            s = start[:, None] + (end - start)[:, None] * z
            ds = (end - start)[:, None] * wz
            y = point + s[:, :, None, None] * omega[:, None]
            w = (
                angular_weight[:, None, None, None]
                * ds[:, :, None, None]
                * omega[:, None]
                / (2 * longitudes)
            )
            samples.append(y.reshape(-1, 3))
            vector_weights.append(w.reshape(-1, 3))
    return np.concatenate(samples), np.concatenate(vector_weights)


def continuous_volume_field(
    current, points, *, order, longitudes, boundary_rule=None, batch_size=2048
):
    """Reconstruct smooth volume currents with endpoint returns.

    ``current(y)`` returns (sample,Cartesian,source) in B*/(mu0 L),
    including at both spheres. Output is (point,Cartesian,source) in B*.
    Every source column is integrated together; source values can be
    contracted with amplitudes before expensive independent audits.

    The two radial continuations carry the boundary's ACTUAL outward
    radial current. Solenoidal, globally balanced sources therefore give
    curl(b)=j inside the gap. An unbalanced source instead retains an
    origin compensation; neither current balance nor div(j)=0 is fixed
    silently. Only energy OUTSIDE the physical domain is excluded;
    their field inside the gap enters the complete physical energy.

    Refining order/longitudes is required to estimate quadrature error.
    This fixed rule does not claim to resolve an arbitrary current jump
    or the grazing cap singularity without source-conforming splitting.

    Optional ``boundary_rule`` maps INNER and OUTER to pairs of
    (positions, weighted_radial_flux). The latter has axes
    (source_point,source) and already contains jr*dS. This allows
    source-aligned endpoint quadrature to be prepared once and reused.
    It must describe the SAME current as the volume callback. Without
    it, each endpoint uses target-centered angular quadrature, which
    resolves the kernel but may undersample the current profile.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    nodes, weights = roots_legendre(order)
    theta, dtheta = np.pi * (nodes + 1) / 2, np.pi * weights / 2
    phi = np.arange(longitudes) * 2 * np.pi / longitudes
    result = []
    for point in points:
        y, w = ray_volume_rule(point, order=order, longitudes=longitudes)
        value = None
        for start in range(0, len(y), batch_size):
            source = current(y[start : start + batch_size])
            part = np.cross(w[start : start + batch_size, :, None], source, axis=1).sum(axis=0)
            value = part if value is None else value + part
        radius = np.linalg.norm(point)
        normal = point / radius
        e1 = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(normal, e1)
        for boundary in (INNER, OUTER):
            if boundary_rule is None:
                directions = (
                    np.cos(theta)[:, None, None] * normal
                    + np.sin(theta)[:, None, None]
                    * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
                ).reshape(-1, 3)
                angular_weight = np.repeat(
                    dtheta * np.sin(theta) * (2 * np.pi / longitudes), longitudes
                )
                positions = boundary * directions
                source = current(positions)
                flux = (
                    boundary**2
                    * np.einsum("pc,pcm->pm", directions, source)
                    * angular_weight[:, None]
                )
            else:
                positions, flux = boundary_rule[boundary]
            kernel = radial_current_kernel(point, positions, boundary)
            value += kernel.T @ flux
        result.append(value)
    return np.stack(result)


def physical_energy_matrix(magnetic, volume_weights, inner_normal_coefficients, degrees):
    """Full gap and lower-potential-ball Gram matrix in audit units.

    ``magnetic`` has axes (point,Cartesian,state), evaluated on the
    physical gap volume rule. Its state columns must contain the FULL
    field: potential, volume FAC and sheets in one common coordinate
    system. In particular, do not add separate self-energy matrices in
    place of evaluating the combined columns. The off-diagonal Gram
    entries retain all cross terms, including between current sectors.

    The regular lower ball continues the TOTAL inner Br. Its Schmidt
    semi-normalized SH coefficients have axes (harmonic,state), with
    no monopole. Orthogonality gives H_ball=a^3 sum(norm_n*Br_i*Br_j/n),
    norm_n=4*pi/(2*n+1). This term also retains all cross terms.
    Radial return currents below/above the gap are not included.

    Return (H_gap,H_ball). Energy is x.T@(H_gap+H_ball)@x/2 and its
    rate is x.T@(H_gap+H_ball)@xdot. To obtain joules multiply H by
    B*^2 L^3/mu0. Quadrature and SH trace resolution require separate
    convergence controls; positivity alone is not physical validation.
    """
    magnetic, volume_weights = np.asarray(magnetic), np.asarray(volume_weights)
    normal, n = np.asarray(inner_normal_coefficients), np.asarray(degrees)
    if np.any(n <= 0):
        raise ValueError("The regular lower ball requires a monopole-free normal trace.")
    gap = np.einsum("pci,pcj,p->ij", magnetic, magnetic, volume_weights, optimize=True)
    ball = normal.T @ ((INNER**3 * 4 * np.pi / (n * (2 * n + 1)))[:, None] * normal)
    return gap, ball


def main():
    """Refine nonuniform IGRF currents independently of a solve."""
    from scripts.tools.check_igrf_current_field import (
        field_line_current_samples,
        nonuniform_current,
    )
    from scripts.tools.check_igrf_mapping import igrf_snapshot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", default=[8, 12, 16])
    parser.add_argument("--curl-step", type=float, default=0.002)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an existing report.")
    x = np.array([1.2, 0.1, 0.3])
    h = args.curl_step
    points = np.vstack((x, x + np.array([side * h * e for e in np.eye(3) for side in (-1, 1)])))
    levels, endpoint_controls = [], []
    with backend_context("numpy"):
        field = igrf_snapshot()
        reference = nonuniform_current(field, x[None], rtol=2e-11)[0]
        for order in (16, 24, 32):
            start = perf_counter()
            boundary_rule = {}
            for r in (INNER, OUTER):
                y, j, w = field_line_current_samples(
                    field, r, order=order, longitude_count=2 * order
                )
                boundary_rule[r] = (y, r * np.einsum("pc,pcm->pm", y, j) * w[:, None])
            # Zeroing the volume source isolates the mathematical return
            # contribution, not a separately balanced model.
            returns = continuous_volume_field(
                lambda y: np.zeros((len(y), 3, 2)),
                points,
                order=2,
                longitudes=4,
                boundary_rule=boundary_rule,
            )
            endpoint_controls.append(
                dict(
                    source_order=order,
                    longitudes=2 * order,
                    return_field=returns.tolist(),
                    flux_balance={
                        str(r): value[1].sum(axis=0).tolist() for r, value in boundary_rule.items()
                    },
                    elapsed_seconds=perf_counter() - start,
                )
            )
            print(f"Endpoint source quadrature {order} finished.", flush=True)
        # The same, finest endpoint rule is reused on every target and
        # volume refinement. No current is fitted to magnetic values.
        for order in args.orders:
            start = perf_counter()
            magnetic = []
            for index, point in enumerate(points):
                magnetic.append(
                    continuous_volume_field(
                        lambda y: nonuniform_current(field, y),
                        point[None],
                        order=order,
                        longitudes=2 * order,
                        boundary_rule=boundary_rule,
                    )[0]
                )
                print(
                    f"Volume order {order}, probe {index + 1}/{len(points)} finished.", flush=True
                )
            magnetic = np.array(magnetic)
            pairs = magnetic[1:].reshape(3, 2, 3, 2)
            dx, dy, dz = (pairs[:, 1] - pairs[:, 0]) / (2 * h)
            curl = np.stack((dy[2] - dz[1], dz[0] - dx[2], dx[1] - dy[0]))
            divergence = dx[0] + dy[1] + dz[2]
            levels.append(
                dict(
                    volume_order=order,
                    longitudes=2 * order,
                    magnetic_field=magnetic.tolist(),
                    curl_B=curl.tolist(),
                    div_B=divergence.tolist(),
                    reference_current=reference.tolist(),
                    relative_current_residual=float(
                        np.linalg.norm(curl - reference) / np.linalg.norm(reference)
                    ),
                    relative_divergence=float(
                        np.linalg.norm(divergence) / np.linalg.norm(reference)
                    ),
                    elapsed_seconds=perf_counter() - start,
                )
            )
            print(
                json.dumps({k: v for k, v in levels[-1].items() if k.startswith("relative_")}),
                flush=True,
            )
    sources = [
        Path(__file__),
        Path(__file__).with_name("check_igrf_current_field.py"),
        Path(__file__).with_name("check_igrf_currents.py"),
        Path(__file__).with_name("check_igrf_mapping.py"),
    ]
    report = dict(
        full_model_accepted=False,
        scope="Unprojected smooth, compact, nonuniform volume FAC reconstruction only; no loaded IGRF solve.",
        assumptions="Degree-13 2020 IGRF; shared alpha on both legs; support u<2.2 is the declared test input.",
        units="L=6371.2 km, B*=30 microtesla, current=B*/(mu0 L).",
        points=points.tolist(),
        curl_step=h,
        endpoint_controls=endpoint_controls,
        levels=levels,
        sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {args.output}; full-model validation remains incomplete.", flush=True)


if __name__ == "__main__":
    main()
