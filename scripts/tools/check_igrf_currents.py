"""Nonuniform FAC and separating-sheet geometry in the 2020 IGRF.

This is a source-space audit, NOT a boundary-loaded evolution solve.
Lengths are in 6371.2 km, magnetic fields in 30 microtesla. The current
unit is B*/(mu0 L), and the sheet-current unit is B*/mu0.

Use actual field-line labels u=apex radius and v=geographic longitude
AT the apex. Neither longitude nor latitude is held fixed along a line.
The separator is u=RM. Its two legs are traced to the ionosphere.
For the fixed snapshot, the relevant apex is a radial maximum, with
one Br=0 root per longitude near RM. This is not a general atlas for
arbitrary background fields, nulls, multiple apices or polar lines.

With X(u,v,s) the field-line chart, magnetic flux conservation gives
F(u,v)=B0.(X_u cross X_v), independent of s, and

    B0 = F grad(u) cross grad(v).

Ordinary FAC is j=alpha(u,v,t) B0. A jump in alpha across u=RM has
no delta current and remains divergence-free. A DISTINCT sheet source
j_sheet=sigma(v,t) B0 delta(u-RM) has surface current and magnetic jump

    K = sigma B0/|grad(u)|,
    [b] = sigma F(RM,v) (I-n n.T) grad(v),    n cross [b] = K.

These are dimensionless equations; physical Ampere's law includes mu0.
The jump is not a global magnetic solution: its divergence-free volume
continuation, Faraday reconstruction and boundary loading remain to be
solved. In particular, b*=F_integral grad(v) is an Ampere primitive,
not a solenoidal magnetic reconstruction.
The tangent projection above specifies the necessary physical jump,
not a pointwise fix to apply to a volume magnetic field.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from kompe.math import as_linear_map, backend_context
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, elementwise
from scipy.special import roots_legendre
from scripts.tools.check_igrf_evolution import INNER_RADIUS_M, OUTER_RADIUS_M, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_mapping import igrf_coefficients, igrf_snapshot

INNER = INNER_RADIUS_M / REFERENCE_RADIUS_M
OUTER = OUTER_RADIUS_M / REFERENCE_RADIUS_M


def apex_position(field, radius, longitude):
    """Find the actual Br=0 point, not a dipole or geographic equator.

    Geographic longitude is radians; radius and longitude broadcast.
    The bracket is appropriate to
    this fixed degree-13 snapshot; finding all roots for an arbitrary
    geomagnetic model is outside this diagnostic's contract.
    """
    radius, longitude = np.broadcast_arrays(radius, longitude)

    def position(mu, r, v):
        horizontal = np.sqrt(1 - mu**2)
        return r[..., None] * np.stack(
            (horizontal * np.cos(v), horizontal * np.sin(v), mu), axis=-1
        )

    def radial_field(mu, r, v):
        x = position(mu, r, v)
        return np.sum(field(x)[0] * x, axis=-1) / r

    root = elementwise.find_root(
        radial_field, (-0.8, 0.8), args=(radius, longitude), tolerances={"xatol": 2e-14}
    )
    if not np.all(root.success):
        raise RuntimeError("The labelled apex bracket did not yield a converged Br=0 root.")
    return position(root.x, radius, longitude)


def apex_leg(field, radius, longitude, direction, *, rtol=2e-12):
    """Trace one apex-to-ionosphere leg and locate its upper crossing.

    Arc length, not radius, is the independent variable. Consequently
    no division by Br or artificial displacement at the apex is needed.
    For u>RM a short portion outside the shell defines the chart only;
    it is excluded from every gap integral. No exterior load, inertia
    or magnetic response is assigned to that geometric continuation.
    """
    start = apex_position(field, radius, longitude)

    def rhs(_s, x):
        B = field(x)[0]
        return direction * B / np.linalg.norm(B)

    def inner(_s, x):
        return np.linalg.norm(x) - INNER

    def upper(_s, x):
        return np.linalg.norm(x) - OUTER

    inner.direction, upper.direction = -1, -1
    inner.terminal = True
    solution = solve_ivp(
        rhs,
        (0, 20),
        start,
        method="DOP853",
        rtol=rtol,
        atol=rtol / 20,
        events=(inner, upper),
        dense_output=True,
    )
    if not solution.success or not solution.t_events[0].size:
        raise RuntimeError("IGRF leg did not reach the ionosphere: " + solution.message)
    if radius > OUTER and not solution.t_events[1].size:
        raise RuntimeError("A cap leg did not cross the upper sphere.")
    entry = float(solution.t_events[1][0]) if radius > OUTER else 0.0
    return dict(curve=solution.sol, length=float(solution.t[-1]), entry=entry)


def apex_sphere_samples(field, apex_radii, longitudes, radius, *, rtol=2e-10):
    """Intersect labelled tubes with a sphere and compute its measure.

    All lengths are reference radii. The flattened labels must have
    u > radius: a grazing intersection has no ordinary surface density.
    Return positions, B0 and dOmega/(du dv), with both legs as the first
    axis. An array of radii adds a second axis; each tube is traced only
    once, to the innermost radius. Flux conservation gives
    dOmega = |F/Br| du dv / radius**2.
    A change u=radius+t**2 removes this integrable apex singularity.
    No finite-width replacement of a current sheet is involved.

    At the apex X=u*er(theta(u,v),v), Br=0, so
    F=B.(X_u cross X_v)=u*(-sin(theta)*Btheta+theta_v*Bphi).
    Implicit differentiation of Br=0 gives theta_v=-Br_v/Br_theta.
    Only this seed derivative uses a centred angular difference; the
    positions on the sphere are independently integrated with DOP853.
    """
    apex_radii, longitudes = np.broadcast_arrays(apex_radii, longitudes)
    scalar_radius = np.ndim(radius) == 0
    radii = np.atleast_1d(radius)
    if np.any(apex_radii <= radii.max()):
        raise ValueError("Sphere intersections require apex radii strictly above the sphere.")
    u, v = apex_radii.ravel(), longitudes.ravel()
    starts = apex_position(field, u, v)
    theta = np.arccos(starts[:, 2] / u)
    step = 2e-5
    t = theta[:, None] + step * np.array([-1, 1, 0, 0])
    p = v[:, None] + step * np.array([0, 0, -1, 1])
    normal = np.stack((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)), axis=-1)
    Br = np.sum(field(u[:, None, None] * normal)[0] * normal, axis=-1)
    theta_v = -(Br[:, 3] - Br[:, 2]) / (Br[:, 1] - Br[:, 0])
    et = np.stack((np.cos(theta) * np.cos(v), np.cos(theta) * np.sin(v), -np.sin(theta)), axis=-1)
    ep = np.stack((-np.sin(v), np.cos(v), np.zeros_like(v)), axis=-1)
    B = field(starts)[0]
    measures = abs(
        u * (-np.sin(theta) * np.sum(B * et, axis=-1) + theta_v * np.sum(B * ep, axis=-1))
    )
    positions = np.empty((2, len(radii), len(starts), 3))
    # Equal-apex tubes have comparable length scales. Evaluate their
    # common SH background together, but stop EACH at its own sphere
    # crossing. Finished tubes are removed, not advanced underground.
    for u in np.unique(apex_radii):
        indices = np.flatnonzero(apex_radii.ravel() == u)
        for first in range(0, len(indices), 32):
            selected = indices[first : first + 32]
            for leg, direction in enumerate((-1, 1)):
                positions[leg][:, selected] = _sphere_intersections(
                    field, starts[selected], radii, direction, 4 * float(u), rtol
                )
    B = field(positions)[0]
    Br = np.sum(B * positions, axis=-1) / radii[None, :, None]
    area = np.asarray(measures)[None, None] / (radii[None, :, None] ** 2 * abs(Br))
    if scalar_radius:
        return positions[:, 0], B[:, 0], area[:, 0]
    return positions, B, area


def _sphere_intersections(field, starts, radii, direction, limit, rtol):
    """Trace a batch in arclength, removing tubes at individual events.

    The error norm of the combined ODE averages over the batch.
    Tightening its tolerance by sqrt(batch size) preserves the scalar
    per-component error bound. No radius shift or Br division is used.
    """
    result = np.empty((len(radii), len(starts), 3))
    active = np.arange(len(starts))
    position, length = starts, 0.0
    inner = float(radii.min())
    while len(active):
        count = len(active)

        def rhs(_s, flat):
            B = field(flat.reshape(-1, 3))[0]
            return (direction * B / np.linalg.norm(B, axis=1)[:, None]).ravel()

        def crossing(_s, flat):
            return np.linalg.norm(flat.reshape(-1, 3), axis=1).min() - inner

        crossing.terminal, crossing.direction = True, -1
        tolerance = rtol / np.sqrt(count)
        solution = solve_ivp(
            rhs,
            (length, limit),
            position.ravel(),
            method="DOP853",
            rtol=tolerance,
            atol=tolerance / 20,
            events=crossing,
            dense_output=True,
        )
        if not solution.success or not solution.t_events[0].size:
            raise RuntimeError("The labelled IGRF lines did not intersect the sampling sphere.")
        end = solution.y[:, -1].reshape(count, 3)
        before, after = np.linalg.norm(position, axis=1), np.linalg.norm(end, axis=1)
        finished = after <= inner
        # The event solver's root can round to either side of zero.
        # Use its earliest crossing without moving any coordinate.
        finished[np.argmin(after)] = True
        for local, index in enumerate(active):
            for k, radius in enumerate(radii):
                if radius == inner and finished[local]:
                    result[k, index] = end[local]
                elif before[local] >= radius >= after[local]:
                    root = brentq(
                        lambda s, curve=solution.sol, i=local, r=radius: (
                            np.linalg.norm(curve(s).reshape(-1, 3)[i]) - r
                        ),
                        length,
                        solution.t[-1],
                        xtol=2e-14,
                    )
                    result[k, index] = solution.sol(root).reshape(count, 3)[local]
        active = active[~finished]
        position, length = end[~finished], solution.t[-1]
    return result


def apex_chart(field, radius, longitude, direction, fractions, *, step, rtol=2e-12):
    """Sample a local chart and independently differentiate its traces.

    fractions run from the apex (0) to the inner sphere (1). Neighbour
    traces hold this fraction fixed. The returned physical gradients
    account for varying path length; they are NOT spherical gradients.
    Arrays use point-major Cartesian components. This SciPy geometry
    setup is a CPU boundary and is reused for all current amplitudes.
    """
    fractions = np.asarray(fractions)
    leg = apex_leg(field, radius, longitude, direction, rtol=rtol)
    x = leg["curve"](leg["length"] * fractions).T
    derivatives = []
    for du, dv in ((step, 0), (0, step)):
        neighbours = [
            apex_leg(field, radius + side * du, longitude + side * dv, direction, rtol=rtol)
            for side in (-1, 1)
        ]
        minus, plus = [item["curve"](item["length"] * fractions).T for item in neighbours]
        derivatives.append((plus - minus) / (2 * step))
    B = field(x)[0]
    along = direction * leg["length"] * B / np.linalg.norm(B, axis=1)[:, None]
    frame = np.stack((*derivatives, along), axis=-1)
    gradients = np.linalg.inv(frame)
    flux = np.einsum("pc,pc->p", B, np.cross(*derivatives))
    # Independent tangent to the separator: differentiate positions,
    # rather than using the RHS B that defines the coordinate frame.
    lower = np.maximum(fractions - step, 0)
    upper = np.minimum(fractions + step, 1)
    centered = (lower > 0) & (upper < 1)
    nodes = np.where(
        centered[:, None],
        fractions[:, None] + step * np.array([-1, 0, 1]),
        np.where(
            (fractions < 0.5)[:, None],
            fractions[:, None] + step * np.array([0, 1, 2]),
            fractions[:, None] + step * np.array([-2, -1, 0]),
        ),
    )
    derivative_weights = np.where(
        centered[:, None],
        [-0.5, 0, 0.5],
        np.where((fractions < 0.5)[:, None], [-1.5, 2, -0.5], [0.5, -2, 1.5]),
    )
    sample = leg["curve"](leg["length"] * nodes.ravel()).T.reshape(-1, 3, 3)
    geometric_tangent = np.einsum("pj,pjc->pc", derivative_weights / step, sample)
    geometric_normal = np.cross(derivatives[1], geometric_tangent)
    geometric_normal /= np.linalg.norm(geometric_normal, axis=1)[:, None]
    return dict(
        positions=x,
        field=B,
        frame=frame,
        gradients=gradients,
        jacobian=np.linalg.det(frame),
        flux=flux,
        direction=direction,
        radius=radius,
        longitude=longitude,
        fractions=fractions,
        entry_fraction=leg["entry"] / leg["length"],
        length=leg["length"],
        geometric_normal=geometric_normal,
    )


def cap_balance(field, latitude_order, longitude_count, *, step=2.5e-4):
    """Return the explicit net-current constraint for a finite cap belt.

    Integrate flux in u in [RM, RM+0.08], v in [0,2pi]. For each leg
    use columns (1, cos(v), sin(2v)). The signed row multiplies the six
    independent source coefficients and gives total radial current on
    EITHER bounding sphere. A curl-generated magnetic field requires
    this row times the coefficients to vanish on each sphere. Local
    div(j)=0 alone only equates the two fluxes; it does not make them
    zero. Nothing is silently balanced or projected out here.

    This compact diagnostic belt is not the whole polar cap. Its sharp
    edges are field aligned and do not themselves add delta currents.
    """
    nodes, weights = roots_legendre(latitude_order)
    radii = OUTER + 0.04 * (nodes + 1)
    longitudes = np.arange(longitude_count) * 2 * np.pi / longitude_count
    balance = np.zeros(3)
    for radius, weight in zip(radii, weights * 0.04, strict=True):
        for longitude in longitudes:
            x = apex_position(field, radius, longitude)
            du = (
                apex_position(field, radius + step, longitude)
                - apex_position(field, radius - step, longitude)
            ) / (2 * step)
            dv = (
                apex_position(field, radius, longitude + step)
                - apex_position(field, radius, longitude - step)
            ) / (2 * step)
            flux = field(x)[0] @ np.cross(du, dv)
            balance += (
                weight
                * 2
                * np.pi
                / longitude_count
                * abs(flux)
                * np.array([1, np.cos(longitude), np.sin(2 * longitude)])
            )
    return np.r_[balance, -balance]


def probe_polynomial(position):
    """Independent Cartesian test function and its exact gradient."""
    x, y, z = np.asarray(position).T
    value = x * y + 0.2 * z**3 + 0.1 * x**2 * z
    gradient = np.stack((y + 0.2 * x * z, x, 0.6 * z**2 + 0.1 * x**2), axis=-1)
    return value, gradient


def current_arrays(chart):
    """Return ordinary volume-current, sheet-current and jump columns.

    These FOUR prescribed source coordinates can evolve independently:
    constant, varying apex radius, cos(v), and sin(2v). Their nonuniform
    amplitudes are transported on field lines, not geographic meridians.
    The sheet has two independent longitudinal columns. For a complete
    separator without a line source, both legs share sheet amplitudes.
    The arrays are geometry-only; converting them to LinearMaps needs
    no custom object and no tracing inside time integration.
    """
    u, v = chart["radius"], chart["longitude"]
    alpha = np.array([1.0, 8 * (u - OUTER), np.cos(v), np.sin(2 * v)])
    sigma = np.array([np.cos(v), np.sin(2 * v)])
    volume = chart["field"][..., None] * alpha
    grad_u, grad_v = chart["gradients"][:, :2].transpose(1, 0, 2)
    sheet = chart["field"][..., None] / np.linalg.norm(grad_u, axis=1)[:, None, None] * sigma
    # Use ONE seed flux, not the pointwise flux, so the jump condition
    # independently checks flux conservation in the traced chart.
    normal = grad_u / np.linalg.norm(grad_u, axis=1)[:, None]
    surface_gradient = grad_v - normal * np.sum(normal * grad_v, axis=1)[:, None]
    jump = chart["flux"][0] * surface_gradient[..., None] * sigma
    return volume, sheet, jump


def source_history(time):
    """Nonconstant manufactured FAC and sheet coefficients and rates.

    These histories test reuse, differentiation and current continuity.
    They are prescribed sources, NOT a solution of the coupled loads.
    """
    return (
        np.array([1 + 0.2 * np.sin(time), 0.3 * np.cos(time), 0.4 * np.sin(2 * time), 0.2 * time]),
        np.array([0.2 * np.cos(time), -0.3 * np.sin(time), 0.8 * np.cos(2 * time), 0.2]),
        np.array([0.3 * np.cos(time), 0.2 * np.sin(2 * time)]),
        np.array([-0.3 * np.sin(time), 0.4 * np.cos(2 * time)]),
    )


def chart_checks(chart, weights):
    """Check signed source terms, not a residual of an evolution solve.

    The integration-by-parts identity uses an independent Cartesian
    polynomial. Positive volume and sheet measures are calculated from
    traced geometry, not imposed using magnetic-flux conservation.
    """
    flux, B = chart["flux"], chart["field"]
    grad_u = chart["gradients"][:, 0]
    normal = grad_u / np.linalg.norm(grad_u, axis=1)[:, None]
    volume, sheet, jump = current_arrays(chart)
    _, gradient = probe_polynomial(chart["positions"])
    values, _ = probe_polynomial(chart["positions"][[0, -1]])
    alpha = np.array(
        [
            1,
            8 * (chart["radius"] - OUTER),
            np.cos(chart["longitude"]),
            np.sin(2 * chart["longitude"]),
        ]
    )
    sigma = np.array([np.cos(chart["longitude"]), np.sin(2 * chart["longitude"])])
    endpoint = chart["direction"] * abs(flux[0]) * (values[1] - values[0])
    volume_integral = np.einsum("p,pc,pcm->m", weights * abs(chart["jacobian"]), gradient, volume)
    area = np.linalg.norm(np.cross(chart["frame"][:, :, 1], chart["frame"][:, :, 2]), axis=1)
    sheet_integral = np.einsum("p,pc,pcm->m", weights * area, gradient, sheet)
    jump_curl = np.cross(normal[..., None], jump, axis=1)
    # Wrong geographic-longitude transport is deliberately NOT constant
    # on an IGRF line. Check that the independent weak test detects it.
    phi = np.arctan2(chart["positions"][:, 1], chart["positions"][:, 0])
    wrong_alpha = 1 + 0.3 * np.cos(phi) + 0.2 * np.sin(2 * phi)
    wrong_integral = np.einsum(
        "p,pc,pc->", weights * abs(chart["jacobian"]) * wrong_alpha, gradient, B
    )
    wrong_endpoint = (
        chart["direction"]
        * abs(flux[0])
        * (wrong_alpha[-1] * values[1] - wrong_alpha[0] * values[0])
    )
    primitive_jump = flux[0] * chart["gradients"][:, 1]
    return dict(
        flux_relative_error=float(np.max(abs(flux / flux[0] - 1))),
        magnetic_tangency_relative_error=float(
            np.max(abs(np.sum(chart["geometric_normal"] * B, axis=1)) / np.linalg.norm(B, axis=1))
        ),
        volume_weak_terms=[volume_integral.tolist(), (endpoint * alpha).tolist()],
        volume_weak_relative_error=float(
            np.linalg.norm(volume_integral - endpoint * alpha) / np.linalg.norm(endpoint * alpha)
        ),
        sheet_weak_terms=[sheet_integral.tolist(), (endpoint * sigma).tolist()],
        sheet_weak_relative_error=float(
            np.linalg.norm(sheet_integral - endpoint * sigma) / np.linalg.norm(endpoint * sigma)
        ),
        ampere_jump_relative_error=float(
            np.linalg.norm(jump_curl - sheet) / np.linalg.norm(sheet)
        ),
        normal_jump_relative_error=float(
            np.linalg.norm(np.einsum("pc,pcm->pm", normal, jump)) / np.linalg.norm(jump)
        ),
        uncorrected_primitive_normal_jump=float(
            np.linalg.norm(np.sum(normal * primitive_jump, axis=1))
            / np.linalg.norm(primitive_jump)
        ),
        geographic_longitude_negative_control=float(
            abs(wrong_integral - wrong_endpoint) / abs(endpoint)
        ),
    )


def connectivity_check(field, longitude, offsets=(0.008, 0.002, 0.0005)):
    """Check both sides of the actual closed/cap separating surface.

    At u<RM there is one connected ionosphere-to-ionosphere segment.
    At u>RM there are two independently loaded cap segments. The
    omitted apex arc is geometric, not a proposed exterior response.
    Independent sheet amplitudes at the two legs would leave a line
    source at their common apex unless an explicit boundary return
    current were supplied. Br=0 alone does not cancel that line source.
    """
    results = []
    for offset in offsets:
        inside = [apex_leg(field, OUTER - offset, longitude, sign) for sign in (-1, 1)]
        outside = [apex_leg(field, OUTER + offset, longitude, sign) for sign in (-1, 1)]
        limit = [apex_leg(field, OUTER, longitude, sign) for sign in (-1, 1)]
        footprint_error = []
        for inner, outer, separator in zip(inside, outside, limit, strict=True):
            x_limit = separator["curve"](separator["length"])
            footprint_error.append(
                [
                    float(np.linalg.norm(inner["curve"](inner["length"]) - x_limit)),
                    float(np.linalg.norm(outer["curve"](outer["length"]) - x_limit)),
                ]
            )
        results.append(
            dict(
                apex_offset=offset,
                closed_outer_crossings=[item["entry"] for item in inside],
                cap_upper_radii=[
                    float(np.linalg.norm(item["curve"](item["entry"]))) for item in outside
                ],
                excluded_arc_length=sum(item["entry"] for item in outside),
                footprint_distances=footprint_error,
            )
        )
    return results


def main():
    """Refine the local current charts and record the bounded claim."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an existing report.")
    records = []
    nodes, weights = roots_legendre(20)
    fractions = np.r_[0, (nodes + 1) / 2, 1]
    weights = np.r_[0, weights / 2, 0]
    with backend_context("numpy"):
        field = igrf_snapshot()
        _, coefficients = igrf_coefficients()
        for longitude in np.deg2rad([15, 110, 235]):
            for direction in (-1, 1):
                refinement = []
                for step in (1e-3, 5e-4, 2.5e-4):
                    chart = apex_chart(field, OUTER, longitude, direction, fractions, step=step)
                    refinement.append(dict(step=step, **chart_checks(chart, weights)))
                record = dict(
                    longitude_deg=float(np.rad2deg(longitude)),
                    direction=direction,
                    refinement=refinement,
                )
                records.append(record)
                print(json.dumps(record), flush=True)
        connectivity = connectivity_check(field, np.deg2rad(110))
        balance = [cap_balance(field, n, m) for n, m in ((3, 12), (5, 24), (7, 48))]
        print(json.dumps({"cap_balance_rows": [row.tolist() for row in balance]}), flush=True)
        # Apply cached geometry to rates without further tracing.
        maps = [
            as_linear_map(array, input_shape=(array.shape[-1],)) for array in current_arrays(chart)
        ]
        history = []
        for time in (0.0, 0.7, 1.8):
            alpha, alpha_dot, sigma, sigma_dot = source_history(time)
            j, jdot = maps[0](alpha), maps[0](alpha_dot)
            K, Kdot, bjump_dot = maps[1](sigma), maps[1](sigma_dot), maps[2](sigma_dot)
            normal = chart["gradients"][:, 0]
            normal = normal / np.linalg.norm(normal, axis=1)[:, None]
            history.append(
                dict(
                    time=time,
                    current_norm=float(np.linalg.norm(j)),
                    current_rate_norm=float(np.linalg.norm(jdot)),
                    sheet_norm=float(np.linalg.norm(K)),
                    jump_rate_error=float(
                        np.linalg.norm(np.cross(normal, bjump_dot) - Kdot) / np.linalg.norm(Kdot)
                    ),
                )
            )
    checks = {
        name: max(item["refinement"][-1][name] for item in records) < tolerance
        for name, tolerance in (
            ("flux_relative_error", 1e-5),
            ("volume_weak_relative_error", 1e-5),
            ("sheet_weak_relative_error", 1e-5),
            ("ampere_jump_relative_error", 1e-5),
            ("normal_jump_relative_error", 1e-12),
            ("magnetic_tangency_relative_error", 1e-5),
        )
    }
    checks["cap_balance_quadrature"] = bool(
        np.linalg.norm(balance[-1] - balance[-2]) / np.linalg.norm(balance[-1]) < 1e-6
    )
    paths = [
        Path(__file__),
        Path("scripts/tools/check_igrf_mapping.py"),
        Path("scripts/tools/check_igrf_evolution.py"),
    ]
    report = dict(
        completed=True,
        source_geometry_checks_passed=all(checks.values()),
        full_model_accepted=False,
        scope="Nonuniform prescribed current histories and actual IGRF separator geometry; not a loaded magnetic evolution",
        command=sys.argv,
        background_coefficients=coefficients.tolist(),
        inner_radius_m=INNER_RADIUS_M,
        outer_radius_m=OUTER_RADIUS_M,
        trace_rtol=2e-12,
        line_quadrature_order=20,
        cases=records,
        connectivity=connectivity,
        prescribed_source_history=history,
        cap_balance_rows=[row.tolist() for row in balance],
        checks=checks,
        source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
