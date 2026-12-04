"""Source-space inversion of radial current, without a harmonic cutoff.

This CPU reconstruction audit is NOT a replacement loaded gap solver.
For b_T = er x grad_Omega T, radial Ampere gives

    Delta_Omega T = r * jr,
    T(n) = r/(4*pi) integral log(1-n.n') jr(n') dOmega'.

The Green function has Delta G = delta - 1/(4*pi). Individual source
contributions therefore include their compensating mean; these cancel
only when the complete physical current has zero net flux. A component
must not silently have its physical current mean removed.

Integrate sheet sources as continuous great-circle panels, analytically,
not as isolated wires or sampled delta functions. Geometry and density
are refined independently of magnetic harmonic degree. The poloidal
field, volume sources and loaded evolution remain outstanding.
Lengths and fields use the IGRF audit's reference units (mu0=1).
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre


def arc_green_field(directions, starts, ends):
    """Integrate -n x n'/(4*pi*(1-n.n')) over oriented minor arcs.

    Return Cartesian fields with axes (point, arc, component) for unit
    line density per unit spherical arclength. Endpoints and evaluation
    directions are unit vectors. Arcs have lengths strictly between 0
    and pi. Reversing an arc leaves this density integral unchanged.
    Evaluation ON an arc is singular: use independently specified
    one-sided traces, not a softened kernel or displaced source.

    The antiderivative is elementary. With n'=a*cos(s)+t*sin(s),
    A=n.a, B=n.t, C=|n.(a x t)|, q^2=A^2+B^2, write

        I0 = integral ds/(1-A*cos(s)-B*sin(s)),
        Jc = (A*(I0-L)-B*log(Dend/Dstart))/q^2,
        Js = (B*(I0-L)+A*log(Dend/Dstart))/q^2.

    Algebraic difference formulas below avoid cancellation in I0-L
    near a great-circle pole, and in the logarithm near equal endpoints.
    No length scale or singularity cutoff is introduced.
    """
    directions, starts, ends = map(np.asarray, (directions, starts, ends))
    cross = np.cross(starts, ends)
    sine = np.linalg.norm(cross, axis=-1)
    cosine = np.sum(starts * ends, axis=-1)
    length = np.arctan2(sine, cosine)
    if np.any(sine == 0):
        raise ValueError("An arc needs distinct, non-antipodal endpoints.")
    normal = cross / sine[:, None]
    tangent = np.cross(normal, starts)
    A, B = directions @ starts.T, directions @ tangent.T
    signed_C = directions @ normal.T
    C = abs(signed_C)
    q2 = A**2 + B**2
    half_sine, half_cosine = np.sin(length / 2), np.cos(length / 2)
    middle_projection = A * half_cosine + B * half_sine
    denominator = half_cosine - middle_projection
    if np.any((C == 0) & (denominator <= 0)):
        raise ValueError("The field on a source arc requires a one-sided trace.")
    # atan(I0*C/2) - L/2, without subtracting two nearly equal angles.
    angle_difference = np.arctan2(
        half_sine * (middle_projection - q2 * half_cosine / (1 + C)),
        C * half_sine**2 + denominator * half_cosine,
    )
    # Combine the vector terms BEFORE dividing by C. The separate
    # Jc,Js diverge near an arc, but their normal contributions cancel.
    # This expression retains the finite one-sided magnetic jump.
    signed_delta = np.sign(signed_C) * (2 * angle_difference + length * q2 / (1 + C))
    d_start = np.sum((directions[:, None] - starts[None]) ** 2, axis=-1) / 2
    d_end = np.sum((directions[:, None] - ends[None]) ** 2, axis=-1) / 2
    difference = 2 * half_sine * (A * half_sine - B * half_cosine)
    # Evaluate log(1+x) only for x>=0, also when Dend is very small.
    log_ratio = np.sign(difference) * np.log1p(
        abs(difference) / np.where(difference >= 0, d_start, d_end)
    )
    projection = A[..., None] * starts[None] + B[..., None] * tangent[None]
    numerator = signed_delta[..., None] * np.cross(directions[:, None], normal[None]) - log_ratio[
        ..., None
    ] * (q2[..., None] * normal[None] - signed_C[..., None] * projection)
    result = np.empty_like(numerator)
    np.divide(numerator, q2[..., None], out=result, where=q2[..., None] != 0)
    pole = -np.cross(directions[:, None], sine[:, None] * starts + (1 - cosine[:, None]) * tangent)
    result[q2 == 0] = pole[q2 == 0]
    return result / (4 * np.pi)


def sheet_toroidal_field(directions, vertices, flux, radius):
    """Evaluate closed polygonal sheet curves with exact panel currents.

    ``vertices`` has axes (curve, vertex, Cartesian component), and
    ``flux`` (curve, panel, source). Flux is the integrated outward
    radial current through each arc, integral jr*r^2*dOmega, not point
    samples. Density is constant per spherical arclength on a panel.
    The output has axes (point, Cartesian component, source), in B*.
    Curves close periodically; no edge is silently dropped.
    """
    starts = np.asarray(vertices).reshape(-1, 3)
    ends = np.roll(vertices, -1, axis=1).reshape(-1, 3)
    length = np.arctan2(np.linalg.norm(np.cross(starts, ends), axis=-1), (starts * ends).sum(-1))
    density = np.asarray(flux).reshape(len(starts), -1) / (radius * length[:, None])
    field = arc_green_field(directions, starts, ends)
    return np.einsum("pac,ak->pck", field, density, optimize=True)


def sheet_curve_data(field, radius, longitudes, longitude_degree):
    """Trace the actual IGRF separator and integrate its panel fluxes.

    This is polygonal GEOMETRY approximation, not magnetic smoothing.
    Eight-point quadrature integrates F(v)*sigma(v) on each panel;
    that panel integral is retained by the constant panel density.
    The two half sheets have independent source columns.
    """
    from scripts.tools.check_igrf_currents import OUTER, apex_position, apex_sphere_samples

    v = np.arange(longitudes) * 2 * np.pi / longitudes
    position, background, _ = apex_sphere_samples(field, np.full_like(v, OUTER), v, radius)
    nodes, weights = roots_legendre(8)
    longitude = v[:, None] + (nodes + 1) * np.pi / longitudes
    u = np.full(longitude.size, OUTER)
    longitude = longitude.ravel()
    apex = apex_position(field, u, longitude)
    step = 2e-5
    Xv = (
        apex_position(field, u, longitude + step) - apex_position(field, u, longitude - step)
    ) / (2 * step)
    F = abs(np.sum(field(apex)[0] * np.cross(apex / u[:, None], Xv), axis=-1))
    profile = np.column_stack(
        [np.ones_like(longitude)]
        + [f(m * longitude) for m in range(1, longitude_degree + 1) for f in (np.cos, np.sin)]
    )
    integrated = (
        np.einsum("pqk,q->pk", (F[:, None] * profile).reshape(longitudes, 8, -1), weights)
        * np.pi
        / longitudes
    )
    width = 2 * longitude_degree + 1
    flux = np.zeros((2, longitudes, 2 * width))
    for leg in (0, 1):
        sign = np.sign(np.sum(position[leg] * background[leg], axis=-1))
        flux[leg, :, leg * width : (leg + 1) * width] = sign[:, None] * integrated
    return position / radius, flux


def sheet_toroidal_energy(vertices, flux, *, order):
    """Return H with x.T H x = r^2 integral |b_T|^2 dOmega.

    This is energy per radial interval, NOT the full gap energy.
    Surface integration by parts gives the source-space kernel
    -(log(1-n.n')-(log(2)-1))/(4*pi). The constant fixes zero mean
    of T; it does not remove a physical net-current constraint.

    Panel self-energy has an integrable logarithm, not the infinite
    energy of a wire. Subtract that logarithm analytically. For
    adjacent panels, split the square into two Duffy triangles,
    subtracting their corner logarithm before Gaussian quadrature.
    Other pairs use ordinary quadrature; order refinement checks
    its accuracy (notably for nearly touching distinct curves).
    """
    starts = np.asarray(vertices).reshape(-1, 3)
    ends = np.roll(vertices, -1, axis=1).reshape(-1, 3)
    lengths = np.arctan2(np.linalg.norm(np.cross(starts, ends), axis=-1), (starts * ends).sum(-1))
    tangents = (ends - np.cos(lengths)[:, None] * starts) / np.sin(lengths)[:, None]
    nodes, weights = roots_legendre(order)
    nodes, weights = (nodes + 1) / 2, weights / 2
    angle = lengths[:, None] * nodes
    samples = (
        starts[:, None] * np.cos(angle)[..., None] + tangents[:, None] * np.sin(angle)[..., None]
    )
    K = np.empty((len(starts), len(starts)))
    count = np.shape(vertices)[1]
    i, j = np.triu_indices(len(starts), 1)
    adjacent = (i // count == j // count) & ((j - i == 1) | (j - i == count - 1))
    pairs = np.column_stack((i[~adjacent], j[~adjacent]))
    for first in range(0, len(pairs), 256):
        a, b = pairs[first : first + 256].T
        distance = np.sum((samples[a, :, None] - samples[b, None, :]) ** 2, axis=-1)
        K[a, b] = np.einsum("pij,i,j->p", np.log(distance / 2), weights, weights)
    # Self panel: log(1-cos(s)) = 2*log(s)-log(2)
    # + 2*log(sinc(s/2)). Integrate the first terms exactly.
    K[np.diag_indices(len(starts))] = (
        2 * np.log(lengths)
        - 3
        - np.log(2)
        + 4 * (np.log(np.sinc(angle / (2 * np.pi))) * (1 - nodes)) @ weights
    )
    for a, b in zip(i[adjacent], j[adjacent], strict=True):
        common, left, right = (
            (ends[a], starts[a], ends[b]) if b - a == 1 else (starts[a], ends[a], starts[b])
        )
        left_tangent = (left - np.cos(lengths[a]) * common) / np.sin(lengths[a])
        right_tangent = (right - np.cos(lengths[b]) * common) / np.sin(lengths[b])
        integral = -1.0  # integral of 2*log(max(s,t)) on the square
        for s, t in (
            (nodes[:, None], nodes[:, None] * nodes),
            (nodes[:, None] * nodes, nodes[:, None]),
        ):
            angle_a, angle_b = lengths[a] * s, lengths[b] * t
            displacement = (
                -2
                * np.sin((angle_a + angle_b) / 2)[..., None]
                * np.sin((angle_a - angle_b) / 2)[..., None]
                * common
                + np.sin(angle_a)[..., None] * left_tangent
                - np.sin(angle_b)[..., None] * right_tangent
            ) / nodes[:, None, None]
            integral += np.einsum(
                "ij,i,j->", np.log(np.sum(displacement**2, axis=-1) / 2), nodes * weights, weights
            )
        K[a, b] = integral
    K[j, i] = K[i, j]
    K -= np.log(2) - 1
    source = np.asarray(flux).reshape(len(starts), -1)
    return -(source.T @ K @ source) / (4 * np.pi)


def cap_circulation(vertices, flux, radius, center, angle, *, order):
    """Independently integrate B around a cap and j through it.

    Split the observation circle at geometric panel intersections. This
    resolves an actual magnetic jump, not a chosen width around a sheet.
    Current flux uses panel fractions INSIDE the cap, not derivatives of
    the magnetic field. Each source's uniform Green counterterm is
    returned explicitly; it cancels for a balanced complete source.
    """
    starts = np.asarray(vertices).reshape(-1, 3)
    ends = np.roll(vertices, -1, axis=1).reshape(-1, 3)
    cross = np.cross(starts, ends)
    sine = np.linalg.norm(cross, axis=-1)
    lengths = np.arctan2(sine, np.sum(starts * ends, axis=-1))
    normal = cross / sine[:, None]
    tangent = np.cross(normal, starts)
    center = np.asarray(center)
    e1 = np.cross(np.eye(3)[np.argmin(abs(center))], center)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(center, e1)
    # Solve a*cos(s)+b*sin(s)=c on each oriented source arc.
    a, b = starts @ center, tangent @ center
    magnitude, phase = np.hypot(a, b), np.arctan2(b, a)
    fraction = np.zeros(len(starts))
    cuts = [0.0, 2 * np.pi]
    for i, length in enumerate(lengths):
        source_cuts = [0.0, length]
        if abs(np.cos(angle)) <= magnitude[i]:
            root_angle = np.arccos(np.cos(angle) / magnitude[i])
            for root in (phase[i] - root_angle, phase[i] + root_angle):
                root %= 2 * np.pi
                if 0 < root < length:
                    source_cuts.append(root)
                    intersection = starts[i] * np.cos(root) + tangent[i] * np.sin(root)
                    cuts.append(
                        float(np.arctan2(intersection @ e2, intersection @ e1) % (2 * np.pi))
                    )
        source_cuts = np.sort(source_cuts)
        middle = (source_cuts[:-1] + source_cuts[1:]) / 2
        inside = a[i] * np.cos(middle) + b[i] * np.sin(middle) > np.cos(angle)
        fraction[i] = np.diff(source_cuts) @ inside / length
    cuts = np.unique(cuts)
    nodes, weights = roots_legendre(order)
    width = np.diff(cuts)
    longitude = ((cuts[:-1] + cuts[1:])[:, None] + width[:, None] * nodes) / 2
    measure = (width[:, None] * weights / 2).ravel()
    longitude = longitude.ravel()
    points = np.cos(angle) * center + np.sin(angle) * (
        np.cos(longitude)[:, None] * e1 + np.sin(longitude)[:, None] * e2
    )
    derivative = np.sin(angle) * (
        -np.sin(longitude)[:, None] * e1 + np.cos(longitude)[:, None] * e2
    )
    B = sheet_toroidal_field(points, vertices, flux, radius)
    circulation = radius * np.einsum("p,pc,pck->k", measure, derivative, B)
    current = fraction @ flux.reshape(len(starts), -1)
    counterterm = (1 - np.cos(angle)) / 2 * flux.sum(axis=(0, 1))
    return dict(circulation=circulation, current=current, green_counterterm=counterterm)


def sheet_jump_components(position, background, grad_u):
    """Return required full and toroidal jumps for unit sheet sigma.

    The positive side is increasing u. Full Ampere requires
    [b] = -n_sheet x B0/|grad u|. Radial Ampere alone requires
    [b_T] = Br*(er x grad u)/|grad_S u|^2. Their difference is
    the required poloidal jump, not an optional change of gauge.
    These formulas apply at transverse sphere/sheet intersections;
    the upper grazing endpoint needs its own limiting trace.
    """
    normal = grad_u / np.linalg.norm(grad_u, axis=-1)[:, None]
    full = -np.cross(normal, background) / np.linalg.norm(grad_u, axis=-1)[:, None]
    er = position / np.linalg.norm(position, axis=-1)[:, None]
    horizontal_gradient = grad_u - er * np.sum(er * grad_u, axis=-1)[:, None]
    Br = np.sum(er * background, axis=-1)
    toroidal = (
        Br[:, None] * np.cross(er, grad_u) / np.sum(horizontal_gradient**2, axis=-1)[:, None]
    )
    return full, toroidal


def main():
    """Check reconstruction on a saved, unaccepted history."""
    from kompe import SHBasis
    from kompe.math import backend_context
    from scripts.tools.check_igrf_currents import INNER, OUTER, apex_chart, apex_sphere_samples
    from scripts.tools.check_igrf_loaded import current_moments
    from scripts.tools.check_igrf_mapping import igrf_snapshot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an existing report.")
    history = json.loads(args.history.read_text())
    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if checkpoint_hash != history["source_checkpoint_sha256"]:
        parser.error("The source geometry does not belong to this trajectory.")
    P, M = (history["current_space"][key] for key in ("radial_degree", "longitude_degree"))
    with backend_context("numpy"), np.load(args.checkpoint, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata"]))
        field = igrf_snapshot()
        # Recover the EXACT current-coordinate constraint of this run,
        # using its saved geometry and source quadrature, not a new fit.
        index = metadata["radial_order"] // 2
        node = np.cos(np.pi * (index + 0.5) / metadata["radial_order"])
        radius = OUTER - (OUTER - INNER) * (node + 1) ** 2 / 4
        _, balance = current_moments(
            field,
            SHBasis(1, 1),
            radius,
            radial_degree=P,
            longitude_degree=M,
            order=metadata["source_order"],
            longitudes=metadata["longitudes"],
            cap_profile=metadata["cap_profile"],
            geometry={
                region: tuple(
                    saved[f"geometry_{region}_{name}"][:, index]
                    for name in ("position", "field", "area")
                )
                for region in ("closed", "cap", "sheet")
            },
        )
        Q = np.linalg.qr(balance[:, None], mode="complete")[0][:, 1:]
        count = SHBasis(history["normal_degree"], history["normal_degree"]).coefficient_count
        amplitudes = np.r_[history["states"], history["rates_per_s"]]
        sheet_amplitudes = (amplitudes[:, 2 * count :] @ Q.T)[:, 3 * (P + 1) * (2 * M + 1) :]
        radius = 1.16
        # Fixed caps at real sheet footprints; they include actual
        # separating current and do not move with panel refinement.
        centers, _, _ = apex_sphere_samples(
            field, np.full(2, OUTER), np.array([0.0, np.pi / 2]), radius
        )
        centers = centers.reshape(-1, 3) / radius
        levels = []
        for longitudes in (16, 32, 64, 128, 256):
            vertices, flux = sheet_curve_data(field, radius, longitudes, M)
            checks = []
            for center in centers:
                coarse = cap_circulation(vertices, flux, radius, center, 0.12, order=48)
                fine = cap_circulation(vertices, flux, radius, center, 0.12, order=80)
                values = {key: (sheet_amplitudes @ value).tolist() for key, value in fine.items()}
                values["loop_quadrature_change"] = (
                    sheet_amplitudes @ (fine["circulation"] - coarse["circulation"])
                ).tolist()
                checks.append(values)
            H = sheet_toroidal_energy(vertices, flux, order=16)
            refined_H = sheet_toroidal_energy(vertices, flux, order=24)
            state, rate = np.split(sheet_amplitudes, 2)
            energy = np.einsum("ti,ij,tj->t", state, H, state) / 2
            power = np.einsum("ti,ij,tj->t", state, H, rate)
            refined_energy = np.einsum("ti,ij,tj->t", state, refined_H, state) / 2
            refined_power = np.einsum("ti,ij,tj->t", state, refined_H, rate)
            levels.append(
                dict(
                    panels_per_curve=longitudes,
                    vertices=vertices.tolist(),
                    radial_current_flux=flux.tolist(),
                    checks=checks,
                    toroidal_sheet_energy_per_radial_interval=energy.tolist(),
                    energy_quadrature_change=(refined_energy - energy).tolist(),
                    toroidal_sheet_power_per_radial_interval=power.tolist(),
                    power_quadrature_change=(refined_power - power).tolist(),
                )
            )
            print(f"Checked continuous sheet panels: {longitudes} per half sheet", flush=True)
        jumps = []
        for longitude in (0.0, np.pi / 2):
            for direction in (-1, 1):
                for step in (2e-4, 1e-4):
                    chart = apex_chart(
                        field, OUTER, longitude, direction, np.array([0.2, 0.5, 0.8]), step=step
                    )
                    full, toroidal = sheet_jump_components(
                        chart["positions"], chart["field"], chart["gradients"][:, 0]
                    )
                    jumps.append(
                        dict(
                            longitude_radians=longitude,
                            field_line_direction=direction,
                            geometry_step=step,
                            positions=chart["positions"].tolist(),
                            required_jump=full.tolist(),
                            toroidal_jump=toroidal.tolist(),
                            poloidal_jump_fraction=(
                                np.linalg.norm(full - toroidal, axis=-1)
                                / np.linalg.norm(full, axis=-1)
                            ).tolist(),
                        )
                    )
        report = dict(
            full_model_accepted=False,
            scope="Toroidal SHEET component only, on an unchanged failed loaded trajectory. Neither a new loaded solve nor a full boundary/energy validation.",
            command=sys.argv,
            source_sha256={
                str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (
                    Path(__file__),
                    Path("scripts/tools/check_igrf_currents.py"),
                    Path("scripts/tools/check_igrf_loaded.py"),
                    Path("scripts/tools/check_igrf_mapping.py"),
                    Path("scripts/tools/check_igrf_evolution.py"),
                )
            },
            history_sha256=hashlib.sha256(args.history.read_bytes()).hexdigest(),
            source_checkpoint_sha256=checkpoint_hash,
            times_s=history["times_s"],
            sample_order="all states followed by all rates; no time differencing",
            energy_units="B*^2 L^3/mu0 per dimensionless radial interval; sheet-toroidal contribution ONLY, at each saved time. Power is the analytic state/rate contraction, not boundary work.",
            radius_reference_radii=radius,
            cap_centers=centers.tolist(),
            cap_angular_radius_radians=0.12,
            sheet_amplitudes=sheet_amplitudes.tolist(),
            levels=levels,
            remaining_poloidal_jump=jumps,
        )
        with args.output.open("x") as stream:
            json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
