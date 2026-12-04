"""Boundary-loaded IGRF experiment using continuous current fields.

The energy contains the complete volume-FAC, separating-sheet and
potential fields, including every cross term, plus the regular lower
potential ball. One global constraint balances net current. An optional
potential lifting also enforces lower-footprint electric transmission.
No magnetic angular cutoff is applied to the gap current fields.

This is a CPU validation experiment, not the enabled Simulation API.
A work solve is not by itself a Maxwell/Faraday reconstruction proof.
Saved trajectories must pass independent boundary, current and energy
checks, with quadrature and trial-space refinement kept separate.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import backend_context
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density, endpoint_coordinates
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import drive_amplitude, source_profile, trajectory
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_sheet_field import continuous_sheet_field, footprint_potential_array
from scripts.tools.check_igrf_tube_field import (
    cap_potential_array,
    lower_sheet_current_array,
    prepare_tube_geometry,
    tube_current_field,
    tube_jacobian,
    tube_radius,
    tube_sheet_geometry,
)
from scripts.tools.check_igrf_volume_field import physical_energy_matrix


def chart_quadrature(
    geometries,
    domain,
    *,
    order,
    longitudes,
    coordinate="angle",
    radial_intervals=None,
    radial_breakpoints=(),
):
    """Physical measures from the interpolated field-line chart.

    Each connected region is integrated separately, without smoothing
    its boundary. Coordinates are angle, apex longitude and fraction.
    Jacobians are differentiated geometrically, not inferred from B0.

    ``dipole_mu`` integrates in the dipole sine latitude: at the lower
    sphere for closed lines, and at the upper sphere for caps. The cap
    labels are identical at both endpoints, permitting direct ribbon
    comparisons. This only changes quadrature nodes and their Jacobian;
    positions, physical measures and B0 still use the actual IGRF chart.
    ``endpoint_mu`` uses mu=mu_max*sin(pi*t/2)^2, t in [0,1].
    This resolves logarithms at grazing and square roots at the poles
    by a change of integration variable, without modifying a field.
    The angle rule remains available for independent convergence checks.

    radial_intervals splits the normalized coordinate at uniform knots,
    with `order` Gauss points per interval. This integrates local
    potential pieces separately; it does not change the geometry or
    smooth their joins. The endpoint coordinate change is retained.
    For the angle rule this coordinate is 2*angle/pi; for the mu rules
    it is mu/mu_max. Additional radial_breakpoints split that coordinate
    at local refinement knots, without changing the source geometry.
    A region-keyed mapping permits different closed/cap knots.
    """
    if coordinate not in ("angle", "dipole_mu", "endpoint_mu"):
        raise ValueError("Choose angle, dipole_mu or endpoint_mu quadrature coordinates.")
    if coordinate != "angle" and domain == "volume":
        raise ValueError("The dipole_mu rule is for boundary integrals only.")
    nodes, node_weights = roots_legendre(order)
    if radial_intervals is not None or len(radial_breakpoints):
        if domain == "volume" or (radial_intervals is not None and radial_intervals < 1):
            raise ValueError(
                "Knot-split integration requires a boundary rule and positive intervals."
            )
    v, wv = np.arange(longitudes) * 2 * np.pi / longitudes, 2 * np.pi / longitudes
    t, wt = (
        ((nodes + 1) / 2, node_weights / 2)
        if domain == "volume"
        else ([int(domain == "inner")], [1])
    )
    blocks = []
    for region in ("cap",) if domain == "upper" else ("closed", "cap"):
        z, w = nodes, node_weights
        if radial_intervals is not None or len(radial_breakpoints):
            breaks = (
                radial_breakpoints[region]
                if isinstance(radial_breakpoints, dict)
                else radial_breakpoints
            )
            edges = np.union1d(np.linspace(0, 1, (radial_intervals or 1) + 1), breaks)
            if edges[0] != 0 or edges[-1] != 1:
                raise ValueError("Radial breakpoints must lie inside the unit interval.")
            if coordinate == "endpoint_mu":
                edges = 2 / np.pi * np.arcsin(np.sqrt(edges))
            midpoint, halfwidth = (edges[1:] + edges[:-1]) / 2, np.diff(edges) / 2
            z = (2 * (midpoint[:, None] + halfwidth[:, None] * z) - 1).ravel()
            w = (2 * halfwidth[:, None] * w).ravel()
        angle, wa = (z + 1) * np.pi / 4, w * np.pi / 4
        if coordinate != "angle":
            mu_max = np.sqrt(1 - INNER / OUTER) if region == "closed" else 1
            if coordinate == "endpoint_mu":
                s = (z + 1) / 2
                mu = mu_max * np.sin(np.pi * s / 2) ** 2
                wm = mu_max * np.pi * np.sin(np.pi * s) * w / 4
            else:
                mu, wm = (z + 1) * mu_max / 2, w * mu_max / 2
            if region == "closed":
                # u-INNER = INNER*mu^2/(1-mu^2). Cancel mu
                # analytically, rather than subtracting nearby radii.
                scale = np.sqrt(INNER / (OUTER - INNER))
                angle = np.arcsin(scale * mu / np.sqrt(1 - mu**2))
                wa = wm * scale / ((1 - mu**2) ** 1.5 * np.cos(angle))
            else:
                angle = np.arcsin(mu)
                wa = wm / np.sqrt(1 - mu**2)
        labels = np.stack(np.meshgrid(angle, v, t, indexing="ij"), axis=-1).reshape(-1, 3)
        weights = np.broadcast_to(
            wa[:, None, None] * wv * np.asarray(wt), (len(z), longitudes, len(t))
        ).ravel()
        x, dx = tube_jacobian(geometries[region], labels)
        surface = np.cross(dx[:, 0], dx[:, 1])
        measure = (
            abs(np.sum(surface * dx[:, 2], axis=-1))
            if domain == "volume"
            else np.linalg.norm(surface, axis=-1)
        )
        for leg in (0, 1):
            blocks.append(
                dict(
                    points=x[:, leg],
                    labels=labels,
                    weights=weights * measure[:, leg],
                    region=np.full(len(labels), int(region == "cap")),
                    leg=np.full(len(labels), leg),
                )
            )
    return {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}


def current_flux_balance(geometries, *, radial_degree, longitude_degree):
    """Net outward current of each volume/sheet source on this geometry."""
    z, w = roots_legendre(64)
    v = np.arange(128) * 2 * np.pi / 128
    a, longitude = np.broadcast_arrays((z[:, None] + 1) * np.pi / 4, v)
    density = current_flux_density(
        geometries["cap"]["boundaries"][INNER],
        a,
        longitude,
        radial_degree=radial_degree,
        longitude_degree=longitude_degree,
        cap_profile="grazing",
    )
    cap = np.einsum("avk,a->k", density.reshape(64, 128, -1), w) * np.pi / 4 * 2 * np.pi / 128
    sheet = tube_sheet_geometry(geometries["cap"])
    flux = np.real(np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"])
    profile = source_profile("sheet", np.full_like(v, OUTER), v, radial_degree, longitude_degree)
    sheet_balance = flux @ profile * 2 * np.pi / 128
    return np.r_[np.zeros_like(cap), cap, -cap, sheet_balance, -sheet_balance]


def current_coordinates(geometries, *, radial_degree, longitude_degree):
    """Remove only net current through a sphere, including both sheets.

    Raw coordinates are closed alpha, the two cap alphas, then the
    two sheet sigmas (legs run along -B0,+B0 from their apex).
    Orthogonal coordinates span this explicit single constraint;
    no small singular values or physical modes are discarded.
    """
    balance = current_flux_balance(
        geometries, radial_degree=radial_degree, longitude_degree=longitude_degree
    )
    coordinates = np.linalg.qr(balance[:, None], mode="complete")[0][:, 1:]
    return coordinates, balance


def current_field_array(
    geometries, samples, *, order, radial_degree, longitude_degree, progress=False, checkpoint=None
):
    """Continuous current columns at known observation labels.

    Off-region sources remain included. Their Duffy split is on the
    nearest separator, not a truncation of the integration domain.
    Fixed quadrature order is deliberately explicit: its error must be
    checked, especially near upper tangency, before accepting a solve.
    """
    volume = []
    sheets = []
    signature = dict(
        points=samples["points"],
        labels=samples["labels"],
        region=samples["region"],
        options=np.array([order, radial_degree, longitude_degree]),
        sheet_rule=np.array("adaptive-curve-without-artificial-splits"),
        endpoint_rule=np.array("graded-normal-duffy"),
        geometry_hash=np.array(
            hashlib.sha256(
                b"".join(
                    g["coefficients"].tobytes() + g["boundaries"][INNER]["coefficients"].tobytes()
                    for g in geometries.values()
                )
            ).hexdigest()
        ),
    )
    if checkpoint is not None and checkpoint.exists():
        with np.load(checkpoint) as stored:
            if any(
                key not in stored or not np.array_equal(stored[key], value)
                for key, value in signature.items()
            ):
                raise ValueError("Current-field checkpoint belongs to a different calculation.")
            volume = stored["volume"]
            sheets = list(stored["sheets"])
    started = perf_counter()
    for i in range(0 if len(volume) else len(samples["points"])):
        point, labels, target_region = (
            samples["points"][i],
            samples["labels"][i],
            samples["region"][i],
        )
        fields = []
        region_name = ("closed", "cap")[target_region]
        radius = tube_radius(region_name, labels[0], labels[2])[0]
        for region in ("closed", "cap"):
            g = geometries[region]
            split = labels.copy()
            if region != region_name:
                split[0] = 0 if region == "cap" else np.pi / 2
                split[2] = np.sqrt((OUTER - radius) / (OUTER - INNER))
            fields.append(
                tube_current_field(
                    g,
                    point,
                    split,
                    order=order,
                    radial_degree=radial_degree,
                    longitude_degree=longitude_degree,
                    cap_profile="grazing",
                )
            )
        volume.append(np.concatenate(fields, axis=-1))
        if progress and (i + 1) % 32 == 0:
            print(
                f"current fields {i + 1}/{len(samples['points'])}: {perf_counter() - started:.1f}s",
                flush=True,
            )
    sheet_geometry = tube_sheet_geometry(geometries["cap"])
    volume = np.asarray(volume)
    if checkpoint is not None:
        np.savez_compressed(checkpoint, volume=volume, sheets=np.asarray(sheets), **signature)
    for start in range(len(sheets), len(volume), 24):
        part = slice(start, start + 24)
        B, _ = continuous_sheet_field(
            sheet_geometry,
            samples["points"][part],
            longitude_degree=longitude_degree,
            rtol=2e-6,
            atol=2e-8,
            probe_longitudes=samples["labels"][part, 1],
        )
        sheets.extend(B)
        if checkpoint is not None:
            np.savez_compressed(checkpoint, volume=volume, sheets=np.asarray(sheets), **signature)
        if progress:
            print(f"sheet fields {min(start + 24, len(volume))}/{len(volume)}", flush=True)
    return np.concatenate((volume, np.asarray(sheets)), axis=-1)


def spherical_arrays(points, basis, *, include_gradient=True):
    """Schmidt harmonics and optional Cartesian angular gradients.

    Scalar Green integrals do not need derivative bases. Return None
    for the gradient when it was not requested.
    """
    r = np.linalg.norm(points, axis=-1)
    n = points / r[:, None]
    theta = np.arctan2(np.hypot(n[:, 0], n[:, 1]), n[:, 2])
    phi = np.arctan2(n[:, 1], n[:, 0])
    grid = SphericalGrid(theta=np.rad2deg(theta), phi=np.rad2deg(phi))
    # The derivative evaluation also prepares the Legendre values.
    # Request it first so the scalar evaluation reuses the same table.
    derivative = (
        np.asarray(basis.surface_gradient_array(grid, persist=False)) if include_gradient else None
    )
    Y = np.asarray(basis.scalar_evaluation_array(grid, persist=False))
    if not include_gradient:
        return r, n, Y, None
    et = np.column_stack(
        (np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta))
    )
    ep = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
    gradient = et[..., None] * derivative[0, :, None] + ep[..., None] * derivative[1, :, None]
    return r, n, Y, gradient


def potential_field_array(points, basis):
    """Two free harmonic traces; neither total Br is clamped."""
    r, normal, Y, gradient = spherical_arrays(points, basis)
    degree = np.asarray(basis.n)
    N = degree * (degree + 1)
    A, B = (INNER / OUTER) ** (degree - 1), (INNER / OUTER) ** (degree + 2)
    fields = []
    for side in (0, 1):
        regular = (
            (r[:, None] / OUTER) ** (degree - 1) * (-B if side == 0 else 1) / (N * (1 - A * B))
        )
        irregular = (
            (INNER / r[:, None]) ** (degree + 2) * (1 if side == 0 else -A) / (N * (1 - A * B))
        )
        fields.append(
            normal[..., None] * Y[:, None] * (N * (regular + irregular))[:, None]
            + gradient * ((degree + 1) * regular - degree * irregular)[:, None]
        )
    return np.concatenate(fields, axis=-1)


def regular_upper_potential(points, basis, *, above_degree):
    """Solid harmonics regular throughout the gap AND lower ball.

    psi=(r/R)^l Y_lm has unit scalar trace at the upper sphere. Its
    gradient adds no lower sheet current: the magnetic field is the
    same on either side of the ionosphere. Return B and scalar psi.
    """
    r, normal, Y, gradient = spherical_arrays(points, basis)
    keep = np.asarray(basis.n) > above_degree
    n, Y, gradient = np.asarray(basis.n)[keep], Y[:, keep], gradient[..., keep]
    radial = (r[:, None] / OUTER) ** n
    return (
        (normal[..., None] * (n * Y)[:, None] + gradient) * (radial / r[:, None])[:, None],
        radial * Y,
    )


def inner_trace_projection(points, weights, magnetic, basis):
    """L2 normal trace and its regular potential continuation below a.

    This is the one explicit angular projection still in the assembly:
    the lower potential ball. Report its residual; it is not permission
    to alter the physical gap field or hide a mismatch of normal B.
    """
    _, n, Y, gradient = spherical_arrays(points, basis)
    degree = np.asarray(basis.n)
    Br = np.einsum("pc,pck->pk", n, magnetic)
    coefficients = (Y.T @ (weights[:, None] * Br)) / (INNER**2 * 4 * np.pi / (2 * degree + 1))[
        :, None
    ]
    lower = n[..., None] * (Y @ coefficients)[:, None] + gradient @ (
        coefficients / degree[:, None]
    )
    residual = Br - Y @ coefficients
    return coefficients, lower, residual


def potential_energy_blocks(tables, coordinates, basis):
    """Exact potential self-energy and boundary-integrated cross energy.

    Write b_p=grad(psi_p) in the gap, and psi_-=a*q_p/n below it.
    Solenoidality gives Green's identity (in units with mu0=1)::

        <b_p,b> = integral_R psi_p*b_r
                  - integral_a (psi_p-psi_-)*b_r.

    This includes the regular lower ball. Only the current field's
    normal traces require quadrature; potential--potential products
    use harmonic orthogonality exactly. There is no angular cutoff of
    the current field. These are physical energy entries, not extra
    boundary constraints or a replacement of the current self-energy.
    """
    n = np.asarray(basis.n)
    count = len(n)
    A, B = (INNER / OUTER) ** (n - 1), (INNER / OUTER) ** (n + 2)
    denominator = n * (n + 1) * (1 - A * B)
    # Scalar potentials at the boundaries, per unit normal harmonic.
    inner = INNER * np.stack((-(n + 1) * A * B - n, (2 * n + 1) * A)) / denominator
    upper = OUTER * np.stack((-(2 * n + 1) * B, (n + 1) + n * A * B)) / denominator
    inner = -inner
    inner[0] += INNER / n
    norm = 4 * np.pi / (2 * n + 1)
    self_energy = np.zeros((2 * count, 2 * count))
    cross_energy = np.zeros((2 * count, coordinates.shape[1]))
    indices = np.arange(count)
    for side, (domain, radius, trace) in enumerate(
        (("inner", INNER, inner), ("upper", OUTER, upper))
    ):
        for row in (0, 1):
            self_energy[row * count + indices, side * count + indices] = (
                radius**2 * norm * trace[row]
            )
        table = tables[domain]
        _, normal, Y, _ = spherical_arrays(table["points"], basis)
        Br = np.einsum("pc,pck->pk", normal, table["magnetic"] @ coordinates)
        moments = Y.T @ (table["weights"][:, None] * Br)
        cross_energy += (trace[..., None] * moments).reshape(2 * count, -1)
    return self_energy, cross_energy


def boundary_electric(field, points, magnetic, *, lower=None, sheet_current=None):
    """Load currents and full ideal electric fields, in audit units.

    B is in B*, lengths in L; E is in B* L / second, so curl(E)
    directly gives the dimensionless magnetic rate per second. The
    lower law retains Pedersen/Hall signs; the upper law is passive.
    Its normal E includes the homogeneous ideal extension, and the
    prescribed -v cross B0 drive already includes all three components.
    """
    n = points / np.linalg.norm(points, axis=-1)[:, None]
    B = field(points)[0]
    magnitude = np.linalg.norm(B, axis=-1)
    b = B / magnitude[:, None]
    if lower is not None or sheet_current is not None:
        K = (
            sheet_current
            if sheet_current is not None
            else np.cross(n, (magnetic - lower).transpose(2, 0, 1)).transpose(1, 2, 0)
        )
        SigmaP, SigmaH = 5 * (1 + 0.2 * n[:, 2]), 3 * (1 + 0.1 * n[:, 0])
        etaP, etaH = SigmaP / (SigmaP**2 + SigmaH**2), SigmaH / (SigmaP**2 + SigmaH**2)
        hall = np.cross(K.transpose(2, 0, 1), b).transpose(1, 2, 0)
        # b cross (K cross b) preserves the small positive grazing
        # resistance without subtracting nearly equal components.
        perpendicular = np.cross(b, hall.transpose(2, 0, 1)).transpose(1, 2, 0)
        E = (etaP[:, None, None] * perpendicular + etaH[:, None, None] * hall) / (
            MU0 * REFERENCE_RADIUS_M
        )
        return K, E, np.zeros_like(points)
    g = -np.cross(n, magnetic.transpose(2, 0, 1)).transpose(1, 2, 0)
    c = np.sum(b * n, axis=-1)
    t = b - c[:, None] * n
    tg = np.einsum("pc,pck->pk", t, g)
    transverse = np.cross(n, b)
    transverse_g = np.einsum("pc,pck->pk", transverse, g)
    speed = (
        MAGNETIC_SCALE_T
        * magnitude
        / np.sqrt(MU0 * 2e-18 + (MAGNETIC_SCALE_T * magnitude / 1e6) ** 2)
    )
    E = (
        speed[:, None, None]
        / REFERENCE_RADIUS_M
        * (
            # Equivalent to g-t*(t.g)/(1+|c|), without cancellation
            # of the small positive impedance at grazing incidence.
            abs(c)[:, None, None] * g
            + transverse[..., None] * (transverse_g / (1 + abs(c))[:, None])[:, None]
            - n[..., None] * (np.sign(c)[:, None] * tg)[:, None]
        )
    )
    velocity = 100 * np.cross([0, 0, 1], n)
    drive = -np.cross(velocity, B) / REFERENCE_RADIUS_M
    return g, E, drive


def assemble_source_system(
    field,
    tables,
    coordinates,
    *,
    normal_degree,
    trace_degree,
    lower_current=None,
    footprint_potentials=False,
):
    """Full energy and boundary work: H xdot = -D x - f d(t)."""
    if trace_degree < normal_degree:
        raise ValueError("The lower trace must include the free potential harmonics.")
    normal_basis = SHBasis(normal_degree, normal_degree, legendre_method="scipy")
    trace_basis = SHBasis(trace_degree, trace_degree, legendre_method="scipy")
    if footprint_potentials and lower_current is None:
        raise ValueError("Footprint potentials require the direct lower current map.")
    extra = tables["inner"]["footprint_potential"].shape[-1] if footprint_potentials else 0
    B = {
        key: np.concatenate(
            (
                potential_field_array(table["points"], normal_basis),
                table["footprint_potential"][:, :3]
                if footprint_potentials
                else np.empty((len(table["points"]), 3, 0)),
                table["magnetic"] @ coordinates,
            ),
            axis=-1,
        )
        for key, table in tables.items()
    }
    inner = tables["inner"]
    count = normal_basis.coefficient_count
    potential_count = 2 * count + extra
    current_normal, _, _ = inner_trace_projection(
        inner["points"], inner["weights"], B["inner"][..., 2 * count :], trace_basis
    )
    # The free potential columns ALREADY have known normal traces.
    # Re-projecting them would add avoidable quadrature/aliasing error.
    # Only the non-harmonic current trace requires sampled projection.
    coefficients = np.zeros((trace_basis.coefficient_count, B["inner"].shape[-1]))
    coefficients[:, 2 * count :] = current_normal
    coefficients[np.flatnonzero(np.asarray(trace_basis.n) <= normal_degree), np.arange(count)] = 1
    _, normal, Y, gradient = spherical_arrays(inner["points"], trace_basis)
    lower = normal[..., None] * (Y @ coefficients)[:, None] + gradient @ (
        coefficients / np.asarray(trace_basis.n)[:, None]
    )
    residual = np.einsum("pc,pck->pk", normal, B["inner"]) - Y @ coefficients
    K = None
    if lower_current is not None:
        potential_K = np.cross(
            normal, (B["inner"][..., : 2 * count] - lower[..., : 2 * count]).transpose(2, 0, 1)
        ).transpose(1, 2, 0)
        footprint_K = (
            np.cross(
                normal,
                (
                    inner["footprint_potential"][:, 4:7]
                    if inner["footprint_potential"].shape[1] == 7
                    else lower_current[..., -extra:]
                ).transpose(2, 0, 1),
            ).transpose(1, 2, 0)
            if extra
            else np.empty((len(normal), 3, 0))
        )
        K = np.concatenate((potential_K, footprint_K, lower_current @ coordinates), axis=-1)
    gap, ball = physical_energy_matrix(
        B["volume"], tables["volume"]["weights"], coefficients, np.asarray(trace_basis.n)
    )
    H = gap + ball
    paired = {key: dict(table, magnetic=B[key][..., 2 * count :]) for key, table in tables.items()}
    potential, cross = potential_energy_blocks(
        paired, np.eye(extra + coordinates.shape[1]), normal_basis
    )
    # The same boundary normal traces enter weak surface Faraday.
    # Do not approximate their energy pairings a second, inconsistent
    # way by volume quadrature. Keep that independent calculation as
    # an error diagnostic, and leave current--current energy unchanged.
    potential_volume_defect = H[:potential_count].copy()
    H[: 2 * count, : 2 * count] = potential
    H[: 2 * count, 2 * count :] = cross
    H[2 * count :, : 2 * count] = cross.T
    footprint_reciprocity_defect = np.empty((0, potential_count))
    if extra:
        pair = np.zeros((extra, len(H)))
        for domain, sign in (("inner", -1), ("upper", 1)):
            table = tables[domain]
            normal = table["points"] / np.linalg.norm(table["points"], axis=-1)[:, None]
            Br = np.einsum("pc,pck->pk", normal, B[domain])
            pair += sign * table["footprint_potential"][:, 3].T @ (table["weights"][:, None] * Br)
        # Symmetric Green bilinear form. Record the two independently
        # quadrature-evaluated directions; symmetry is NOT accuracy.
        e = slice(2 * count, potential_count)
        footprint_reciprocity_defect = np.column_stack(
            (pair[:, : 2 * count] - H[e, : 2 * count], pair[:, e] - pair[:, e].T)
        )
        # Between two potential fields either Green direction is
        # valid. Pair the continuous footprint scalar with the smooth
        # harmonic normal trace, rather than integrating its logarithmic
        # normal field against a smooth scalar. Keep their disagreement
        # above as an independent quadrature diagnostic.
        H[e, : 2 * count] = pair[:, : 2 * count]
        H[: 2 * count, e] = pair[:, : 2 * count].T
        H[e, e] = (pair[:, e] + pair[:, e].T) / 2
        H[e, potential_count:] = pair[:, potential_count:]
        H[potential_count:, e] = pair[:, potential_count:].T
    potential_volume_defect -= H[:potential_count]
    gap = H - ball
    D, f = np.zeros_like(H), np.zeros(len(H))
    for domain in ("inner", "upper"):
        table = tables[domain]
        load, E, drive = boundary_electric(
            field,
            table["points"],
            B[domain],
            lower=lower if domain == "inner" else None,
            sheet_current=K if domain == "inner" else None,
        )
        D += np.einsum("pci,pcj,p->ij", load, E, table["weights"], optimize=True)
        f += np.einsum("pci,pc,p->i", load, drive, table["weights"], optimize=True)
    evolution = np.linalg.solve(H, -np.column_stack((D, f)))
    return dict(
        H=H,
        H_gap=gap,
        H_ball=ball,
        potential_volume_defect=potential_volume_defect,
        footprint_reciprocity_defect=footprint_reciprocity_defect,
        potential_count=np.array(potential_count),
        D=D,
        f=f,
        A=evolution[:, :-1],
        forcing=evolution[:, -1],
        normal_coefficients=coefficients,
        inner_normal_residual=residual,
        inner_magnetic=B["inner"],
    )


def energy_check(assembly, state, rate, times):
    """Energy/work on the supplied trajectory, without re-fitting."""
    U = np.einsum("ti,ij,tj->t", state, assembly["H"], state) / 2
    change = np.einsum("ti,ij,tj->t", state, assembly["H"], rate)
    loss = np.einsum("ti,ij,tj->t", state, assembly["D"], state)
    drive = (state @ assembly["f"]) * drive_amplitude(times)
    defect = change + loss + drive
    return dict(
        energy=U.tolist(),
        energy_rate=change.tolist(),
        loss=loss.tolist(),
        drive_work=drive.tolist(),
        defect=defect.tolist(),
        relative_defect=(abs(defect) / (abs(change) + abs(loss) + abs(drive))).tolist(),
    )


def footprint_transmission_factor(field, points, tangents):
    """Coefficient forced by distributional Faraday at a FAC endpoint.

    With t along the footprint and m=t cross n, the CF load jumps
    along m. A potential cusp adds a DF load jump along t. Finite
    magnetic energy excludes delta-function normal B, so Faraday
    requires [E.t]=0: beta=-R_tm/R_tt * sigma. This is a physical
    interface condition, not a fit to an off-grid residual. R is the
    same fixed Pedersen/Hall law used throughout this experiment.
    """
    n = points / INNER
    t = tangents / np.linalg.norm(tangents, axis=-1)[:, None]
    m = np.cross(t, n)
    loads = np.stack((m, t), axis=-1)
    _, E, _ = boundary_electric(field, points, np.zeros_like(loads), sheet_current=loads)
    resistance = np.einsum("pc,pck->pk", t, E)
    return -resistance[:, 0] / resistance[:, 1]


def lower_potential_array(
    field,
    geometries,
    samples,
    *,
    order,
    radial_degree,
    longitude_degree,
    inner_trace=False,
    transmission_lifting=False,
    grazing_lifting=False,
    progress=False,
):
    """Continuous cap and sheet potentials for lower transmission.

    The grazing lifting includes the cap's square-root cusp as well
    as the sheet's jump. Its columns follow the last raw current
    coordinates (cap legs, then sheet legs); the sheet-only control
    contains just the final sheet coordinates. These are gradient
    fields, not additional FACs. The explicit state embedding fixes
    their singular residues from FAC, never from a measured residual.
    Tying every cap coefficient is a particular finite-space choice;
    bounded combinations can remain independent without changing the
    leading transmission condition (see check_igrf_regular_cap).
    """
    source_weight = (
        (lambda x, xv: footprint_transmission_factor(field, x, xv))
        if transmission_lifting
        else None
    )
    sheet_geometry = tube_sheet_geometry(geometries["cap"])
    sheet = np.empty(
        (
            len(samples["points"]),
            7 if inner_trace and transmission_lifting else 4,
            2 * (2 * longitude_degree + 1),
        )
    )
    error = 0.0
    # Nearby observations share an adaptive source integral. Combining
    # every longitude in one huge vector forces each local refinement
    # to re-evaluate all other observations and exhausts the cache.
    longitudes, membership = np.unique(samples["labels"][:, 1], return_inverse=True)
    for index in range(len(longitudes)):
        rows = np.flatnonzero(membership == index)
        sheet[rows], local_error = footprint_potential_array(
            sheet_geometry,
            samples["points"][rows],
            longitude_degree=longitude_degree,
            inner_trace=inner_trace,
            source_weight=source_weight,
        )
        error = max(error, local_error)
    if not grazing_lifting:
        return sheet, error
    if not transmission_lifting:
        raise ValueError("The grazing lifting requires the resistance-derived source weight.")
    cap = cap_potential_array(
        geometries,
        samples,
        order=order,
        radial_degree=radial_degree,
        longitude_degree=longitude_degree,
        inner_trace=inner_trace,
        source_weight=source_weight,
        progress=progress,
    )
    return np.concatenate((cap, sheet), axis=-1), error


def differential_checks(
    field,
    geometries,
    saved,
    *,
    normal_degree,
    trace_degree,
    radial_degree,
    longitude_degree,
    order,
    step,
    probe_fields=None,
    lower_current_method="projected",
    footprint_potentials=False,
    transmission_lifting=False,
    grazing_lifting=False,
    upper_degree=None,
):
    """Off-grid currents and normal Faraday on one saved trajectory.

    Fourth-order spatial differences differentiate freshly reconstructed
    fields. Rates come only from the saved ODE, never from these checks.
    Volume curls include sheet fields even away from their support.
    This does not yet test distributional electric continuity at sheets.
    """
    basis = SHBasis(normal_degree, normal_degree, legendre_method="scipy")
    upper_basis = (
        SHBasis(upper_degree, upper_degree, legendre_method="scipy")
        if upper_degree is not None
        else None
    )
    if upper_basis is not None and lower_current_method != "direct":
        raise ValueError("Upper-only enrichment requires the direct lower current map.")
    trace_basis = SHBasis(trace_degree, trace_degree, legendre_method="scipy")
    state, rate = saved["state"], saved["rate"]
    coordinates = saved["coordinates"]
    probe_fields = {} if probe_fields is None else probe_fields
    tests = [
        ("volume", "closed", 1, [0.91, 1.31, 0.53]),
        ("volume", "cap", 0, [0.37, 0.41, 0.61]),
        ("inner", "closed", 0, [0.81, 1.17, 1.0]),
        ("inner", "cap", 1, [0.41, 2.13, 1.0]),
        ("upper", "cap", 0, [0.39, 0.71, 0.0]),
    ]
    report = []
    for domain, region, leg, location in tests:
        location = np.array(location)
        axes = 3 if domain == "volume" else 2
        offsets = np.array([k * step * e for e in np.eye(3)[:axes] for k in (-2, -1, 1, 2)])
        labels = np.vstack((location, location + offsets))
        x, jacobian = tube_jacobian(geometries[region], labels)
        x, jacobian = x[:, leg], jacobian[:, :, leg]
        samples = dict(
            points=x,
            labels=labels,
            region=np.full(len(x), int(region == "cap")),
            leg=np.full(len(x), leg),
        )
        key = f"{domain}_{region}_{leg}"
        if key + "_currents" in probe_fields:
            if not np.array_equal(probe_fields[key + "_points"], x):
                raise ValueError("Saved differential probes use different observation points.")
            currents = probe_fields[key + "_currents"]
        else:
            currents = current_field_array(
                geometries,
                samples,
                order=order,
                radial_degree=radial_degree,
                longitude_degree=longitude_degree,
            )
            probe_fields[key + "_currents"], probe_fields[key + "_points"] = currents, x
        footprint = np.empty((len(x), 3, 0))
        if footprint_potentials:
            if key + "_footprint" not in probe_fields:
                probe_fields[key + "_footprint"] = lower_potential_array(
                    field,
                    geometries,
                    samples,
                    order=order,
                    radial_degree=radial_degree,
                    longitude_degree=longitude_degree,
                    inner_trace=domain == "inner",
                    transmission_lifting=transmission_lifting,
                    grazing_lifting=grazing_lifting,
                )[0]
            footprint = probe_fields[key + "_footprint"][:, :3]
        upper = (
            regular_upper_potential(x, upper_basis, above_degree=normal_degree)[0]
            if upper_basis is not None
            else np.empty((len(x), 3, 0))
        )
        potential_count = 2 * basis.coefficient_count + upper.shape[-1] + footprint.shape[-1]
        B = np.concatenate(
            (potential_field_array(x, basis), upper, footprint, currents @ coordinates), axis=-1
        )
        if domain == "volume":
            stencil = B[1:].reshape(3, 4, 3, -1)
            dB = (stencil[:, 0] - 8 * stencil[:, 1] + 8 * stencil[:, 2] - stencil[:, 3]) / (
                12 * step
            )
            dB = np.linalg.solve(jacobian[0], dB.reshape(3, -1)).reshape(3, 3, -1)
            curl = np.stack((dB[1, 2] - dB[2, 1], dB[2, 0] - dB[0, 2], dB[0, 1] - dB[1, 0]))
            divergence = np.einsum("iik->k", dB)
            u = endpoint_coordinates(region, location[:1])[0]
            alpha = source_profile(
                region, u, location[1:2], radial_degree, longitude_degree, cap_profile="grazing"
            )[0]
            source = np.zeros(coordinates.shape[0])
            start = 0 if region == "closed" else (leg + 1) * len(alpha)
            source[start : start + len(alpha)] = alpha
            J = np.zeros_like(curl)
            J[:, potential_count:] = field(x[:1])[0][0, :, None] * (source @ coordinates)
            item = dict(domain=domain, region=region, leg=leg, labels=location.tolist())
            for name, amplitudes in (("state", state), ("rate", rate)):
                reference = J @ amplitudes.T
                defect = (curl - J) @ amplitudes.T
                item[name] = dict(
                    current_norm=np.linalg.norm(reference, axis=0).tolist(),
                    curl_defect=np.linalg.norm(defect, axis=0).tolist(),
                    divergence=(divergence @ amplitudes.T).tolist(),
                )
            report.append(item)
        else:
            lower = None
            K = None
            if domain == "inner":
                _, n, Y, gradient = spherical_arrays(x, trace_basis)
                normal = saved["normal_coefficients"]
                lower = n[..., None] * (Y @ normal)[:, None] + gradient @ (
                    normal / np.asarray(trace_basis.n)[:, None]
                )
                if lower_current_method == "direct":
                    if key + "_sheet_current" not in probe_fields:
                        probe_fields[key + "_sheet_current"] = lower_sheet_current_array(
                            geometries,
                            samples,
                            order=order,
                            radial_degree=radial_degree,
                            longitude_degree=longitude_degree,
                        )
                    count = 2 * basis.coefficient_count
                    potential_K = np.cross(
                        n, (B[..., :count] - lower[..., :count]).transpose(2, 0, 1)
                    ).transpose(1, 2, 0)
                    K = np.concatenate(
                        (
                            potential_K,
                            # Regular upper harmonics continue unchanged
                            # below the sheet: their K is exactly zero.
                            np.zeros_like(upper),
                            np.cross(
                                n,
                                (
                                    probe_fields[key + "_footprint"][:, 4:7]
                                    if transmission_lifting
                                    else probe_fields[key + "_sheet_current"][
                                        ..., -footprint.shape[-1] :
                                    ]
                                ).transpose(2, 0, 1),
                            ).transpose(1, 2, 0)
                            if footprint_potentials
                            else footprint,
                            probe_fields[key + "_sheet_current"] @ coordinates,
                        ),
                        axis=-1,
                    )
            _, E, drive = boundary_electric(field, x, B, lower=lower, sheet_current=K)
            electric = np.einsum("pck,tk->pct", E, state) + drive[..., None] * drive_amplitude(
                saved["times"]
            )
            stencil = electric[1:].reshape(2, 4, 3, -1)
            derivative = (
                stencil[:, 0] - 8 * stencil[:, 1] + 8 * stencil[:, 2] - stencil[:, 3]
            ) / (12 * step)
            n = x[0] / np.linalg.norm(x[0])
            area = n @ np.cross(jacobian[0, 0], jacobian[0, 1])
            curl = (jacobian[0, 1] @ derivative[0] - jacobian[0, 0] @ derivative[1]) / area
            normal_rate = n @ B[0] @ rate.T
            report.append(
                dict(
                    domain=domain,
                    region=region,
                    leg=leg,
                    labels=location.tolist(),
                    normal_rate=normal_rate.tolist(),
                    electric_curl=curl.tolist(),
                    faraday_defect=(normal_rate + curl).tolist(),
                    electric_over_radius=(
                        np.linalg.norm(electric[0], axis=0) / np.linalg.norm(x[0])
                    ).tolist(),
                )
            )
        print(f"independent {domain} {region} leg {leg} complete", flush=True)
    return report, probe_fields


def interface_current_checks(
    field, geometries, saved, *, radial_degree, longitude_degree, order, segments=128
):
    """Finite-area Ampere across both separating half sheets.

    A closed loop on r=1.26 straddles u=R. Compare its magnetic
    circulation with the enclosed volume AND delta-sheet currents.
    The grazing volume contribution is finite and cannot be mistaken
    for a sheet-jump error. Current amplitudes and their rates are taken
    from the same saved solve, without changing either source profile.
    Every scalar-potential contribution has exactly zero circulation;
    integrate only the current field instead of numerically cancelling
    large gradients around the contour.
    """
    from scripts.tools.check_igrf_curve_quadrature import curve_current_array

    P, M = radial_degree, longitude_degree
    width, count = 2 * M + 1, (P + 1) * (2 * M + 1)
    z, w = roots_legendre(8)
    zf, wf = roots_legendre(24)
    v0, v1, radius = 0.9, 1.3, 1.26
    sheet = tube_sheet_geometry(geometries["cap"])
    report = []
    for half_width in (0.04, 0.02):
        amin = np.arcsin(np.sqrt((OUTER - half_width - INNER) / (OUTER - INNER)))
        amax = np.arccos(np.sqrt(OUTER / (OUTER + half_width)))
        # Positive orientation in (u,v); split each u edge at the sheet.
        edges = [
            ("closed", 0, amin, np.pi / 2, v0, 1),
            ("cap", 0, 0, amax, v0, 1),
            ("cap", 1, v0, v1, amax, 1),
            ("cap", 0, 0, amax, v1, -1),
            ("closed", 0, amin, np.pi / 2, v1, -1),
            ("closed", 1, v0, v1, amin, -1),
        ]
        labels, regions, tangents, positions, weights = [], [], [], [], []
        for region, axis, lo, hi, fixed, direction in edges:
            coordinate = (lo + hi + (hi - lo) * z) / 2
            angle = coordinate if axis == 0 else np.full_like(z, fixed)
            longitude = coordinate if axis == 1 else np.full_like(z, fixed)
            u = endpoint_coordinates(region, angle)[0]
            if region == "closed":
                fraction = np.sqrt((u - radius) / (u - INNER))
            else:
                g = np.sqrt(OUTER) * np.sin(angle)
                h = np.sqrt(OUTER - INNER * np.cos(angle) ** 2)
                quadratic = ((OUTER - INNER) * np.cos(angle) / (g + h)) ** 2
                linear = OUTER - INNER - quadratic
                fraction = (
                    2
                    * (OUTER - radius)
                    / (linear + np.sqrt(linear**2 + 4 * quadratic * (OUTER - radius)))
                )
            q = np.column_stack((angle, longitude, fraction))
            x, dx = tube_jacobian(geometries[region], q)
            tangent = dx[:, axis].copy()
            if axis == 0:
                tangent -= (
                    dx[:, 2]
                    * (np.sum(x * dx[:, 0], axis=-1) / np.sum(x * dx[:, 2], axis=-1))[..., None]
                )
            labels.append(q)
            regions.append(np.full(len(z), int(region == "cap")))
            tangents.append(tangent)
            positions.append(x)
            weights.append(direction * (hi - lo) * w / 2)
        labels, regions = np.concatenate(labels), np.concatenate(regions)
        positions, tangents, weights = (
            np.concatenate(positions),
            np.concatenate(tangents),
            np.concatenate(weights),
        )
        v = (v0 + v1 + (v1 - v0) * zf) / 2
        wv = (v1 - v0) * wf / 2
        apex_labels = np.column_stack((np.zeros_like(v), v, np.zeros_like(v)))
        apex, jac = tube_jacobian(geometries["cap"], apex_labels)
        signed_flux = np.sum(
            field(apex[:, 0])[0] * np.cross(apex[:, 0] / OUTER, jac[:, 1, 0]), axis=-1
        )
        sign = np.sign(signed_flux)
        integrals = []
        for region, lo, hi in (("closed", amin, np.pi / 2), ("cap", 0, amax)):
            angle = (lo + hi + (hi - lo) * zf) / 2
            a, longitude = np.broadcast_arrays(angle[:, None], v)
            density = current_flux_density(
                geometries[region]["boundaries"][INNER],
                a,
                longitude,
                radial_degree=P,
                longitude_degree=M,
                cap_profile="grazing",
            )
            integrals.append(
                np.einsum(
                    "avk,a,v->k", density.reshape(24, 24, count), (hi - lo) * wf / 2, wv * sign
                )
            )
        sheet_flux = np.real(np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"])
        sheet_profile = source_profile("sheet", np.full_like(v, OUTER), v, P, M)
        sheet_integral = (wv * sign * sheet_flux) @ sheet_profile
        for leg in (0, 1):
            samples = dict(
                points=positions[:, leg],
                labels=labels,
                region=regions,
                leg=np.full(len(labels), leg),
            )
            volume = curve_current_array(
                geometries,
                samples,
                order=order,
                segments=segments,
                radial_degree=P,
                longitude_degree=M,
            )
            separating, _ = continuous_sheet_field(
                sheet,
                samples["points"],
                longitude_degree=M,
                rtol=2e-8,
                atol=2e-10,
                probe_longitudes=np.unique(labels[:, 1]),
            )
            magnetic = np.concatenate((volume, separating), axis=-1) @ saved["coordinates"]
            potential_count = saved["state"].shape[-1] - magnetic.shape[-1]
            circulation = np.r_[
                np.zeros(potential_count),
                np.einsum("pck,pc,p->k", magnetic, tangents[:, leg], weights),
            ]
            enclosed = np.zeros(saved["coordinates"].shape[0])
            enclosed[:count] = integrals[0]
            enclosed[(1 + leg) * count : (2 + leg) * count] = integrals[1]
            enclosed[3 * count + leg * width : 3 * count + (leg + 1) * width] = sheet_integral
            expected = np.r_[np.zeros(potential_count), enclosed @ saved["coordinates"]]
            item = dict(
                leg=leg,
                apex_half_width=half_width,
                radius=radius,
                longitude_interval=[v0, v1],
                circulation_operator=circulation.tolist(),
                enclosed_current_operator=expected.tolist(),
                potential_circulation="zero analytically",
            )
            for name in ("state", "rate"):
                amplitudes = saved[name]
                item[name] = dict(
                    circulation=(amplitudes @ circulation).tolist(),
                    enclosed_current=(amplitudes @ expected).tolist(),
                    defect=(amplitudes @ (circulation - expected)).tolist(),
                )
            report.append(item)
            print(
                f"interface current leg {leg}, apex half-width {half_width}: complete", flush=True
            )
    return report


def main():
    """Save a loaded solve or check its spatial fields independently."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reuse-probes",
        type=Path,
        help="Reuse a differential check's current-field columns on a new history.",
    )
    parser.add_argument(
        "--interfaces-only",
        action="store_true",
        help="With --check-history, check finite-area interface currents.",
    )
    parser.add_argument(
        "--reuse-fields",
        type=Path,
        help="Reuse a saved solve's current-field tables; change only potential/trace spaces.",
    )
    parser.add_argument(
        "--reuse-volume",
        type=Path,
        help="Hold a saved volume rule fixed while independently refining boundary quadrature.",
    )
    parser.add_argument(
        "--check-history",
        type=Path,
        help="Check the saved trajectory instead of assembling a new solve.",
    )
    parser.add_argument("--difference-step", type=float, default=0.002)
    parser.add_argument(
        "--geometry", type=Path, help="Saved chart, written on first use and reused unchanged."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="An earlier solve JSON: test that same trajectory with this assembly.",
    )
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--longitudes", type=int, default=8)
    parser.add_argument("--source-order", type=int, default=12)
    parser.add_argument(
        "--footprint-potentials",
        action="store_true",
        help="Add independent, untruncated potential modes on the actual sheet footprints.",
    )
    parser.add_argument(
        "--transmission-lifting",
        action="store_true",
        help="Impose lower tangential-E transmission through a potential lifting.",
    )
    parser.add_argument(
        "--lower-current",
        choices=("projected", "direct"),
        default="direct",
        help="Direct FAC-continuity load, or the earlier projected-normal control.",
    )
    parser.add_argument(
        "--grazing-lifting",
        action="store_true",
        help="Include the continuous grazing FAC cusp in the lower transmission lifting.",
    )
    parser.add_argument("--radial-degree", type=int, default=1)
    parser.add_argument("--longitude-degree", type=int, default=1)
    parser.add_argument("--normal-degree", type=int, default=2)
    parser.add_argument("--trace-degree", type=int, default=4)
    args = parser.parse_args()
    if args.grazing_lifting:
        args.transmission_lifting = True
    if args.transmission_lifting:
        args.footprint_potentials = True
    if (args.interfaces_only or args.reuse_probes) and not args.check_history:
        parser.error("Probe options require --check-history.")
    if (
        sum(bool(value) for value in (args.check_history, args.reuse_fields, args.reuse_volume))
        > 1
    ):
        parser.error("Choose a history check, full-field reuse or volume-only reuse.")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite an existing experiment.")
    started = perf_counter()
    source_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parent.glob("check_igrf_*.py")
    }
    with backend_context("numpy"):
        field = igrf_snapshot()
        geometries = {}
        if args.geometry and args.geometry.exists():
            with np.load(args.geometry) as saved:
                for region in ("closed", "cap"):
                    g = {
                        key: saved[f"{region}_{key}"]
                        for key in ("coefficients", "derivatives", "orders")
                    }
                    g["region"] = region
                    g["boundaries"] = {
                        r: dict(
                            radius=r,
                            region=region,
                            orders=g["orders"],
                            coefficients=saved[f"{region}_{name}"],
                        )
                        for r, name in [(INNER, "inner")]
                        + ([(OUTER, "upper")] if region == "cap" else [])
                    }
                    geometries[region] = g
        else:
            geometries = {
                region: prepare_tube_geometry(
                    field, region, degree=20, along_degree=16, longitudes=40
                )
                for region in ("closed", "cap")
            }
            if args.geometry:
                arrays = {
                    f"{region}_{key}": g[key]
                    for region, g in geometries.items()
                    for key in ("coefficients", "derivatives", "orders")
                }
                arrays.update(
                    {
                        f"{region}_{name}": g["boundaries"][r]["coefficients"]
                        for region, g in geometries.items()
                        for r, name in [(INNER, "inner")]
                        + ([(OUTER, "upper")] if region == "cap" else [])
                    }
                )
                np.savez_compressed(args.geometry, **arrays)
        if args.check_history:
            history = json.loads(args.check_history.read_text())
            options = history["options"]
            metadata = dict(
                source_order=args.source_order,
                difference_step=args.difference_step,
                endpoint_rule="graded-normal-duffy",
                radial_degree=options["radial_degree"],
                longitude_degree=options["longitude_degree"],
                geometry_sha256=hashlib.sha256(
                    b"".join(g["coefficients"].tobytes() for g in geometries.values())
                ).hexdigest(),
            )
            probe_fields = None
            if args.interfaces_only:
                metadata["normal_degree"] = options["normal_degree"]
                metadata["footprint_potentials"] = options.get("footprint_potentials", False)
                metadata["transmission_lifting"] = options.get("transmission_lifting", False)
                metadata["grazing_lifting"] = options.get("grazing_lifting", False)
            if args.reuse_probes:
                old = json.loads(args.reuse_probes.read_text())
                if any(
                    (
                        old.get(key, False)
                        if key
                        in ("footprint_potentials", "transmission_lifting", "grazing_lifting")
                        else old.get(key)
                    )
                    != value
                    for key, value in metadata.items()
                    if not (
                        args.interfaces_only
                        and key
                        in (
                            "normal_degree",
                            "footprint_potentials",
                            "transmission_lifting",
                            "grazing_lifting",
                        )
                    )
                ):
                    raise ValueError(
                        "The saved probes use different sources, geometry or quadrature."
                    )
                if not args.interfaces_only:
                    with np.load(args.reuse_probes.with_suffix(".npz")) as data:
                        probe_fields = dict(data)
                    if any(
                        old.get(key, False) != options.get(key, False)
                        for key in ("transmission_lifting", "grazing_lifting")
                    ):
                        probe_fields = {
                            key: value
                            for key, value in probe_fields.items()
                            if not key.endswith("_footprint")
                        }
            with np.load(args.check_history.with_suffix(".npz")) as data:
                common = {
                    key: options[key]
                    for key in ("radial_degree", "longitude_degree", "normal_degree")
                }
                common["footprint_potentials"] = options.get("footprint_potentials", False)
                common["transmission_lifting"] = options.get("transmission_lifting", False)
                common["grazing_lifting"] = options.get("grazing_lifting", False)
                if args.interfaces_only:
                    if args.reuse_probes:
                        checks = []
                        for original in old["checks"]:
                            item = dict(original)
                            # Every added field is an analytic scalar
                            # gradient in the gap: its closed-contour
                            # circulation is exactly zero. Reuse only
                            # the independently integrated CURRENT
                            # columns, not a previous harmonic cutoff.
                            currents = data["coordinates"].shape[1]
                            potentials = data["state"].shape[1] - currents
                            circulation = np.r_[
                                np.zeros(potentials),
                                np.array(item["circulation_operator"])[-currents:],
                            ]
                            enclosed = np.r_[
                                np.zeros(potentials),
                                np.array(item["enclosed_current_operator"])[-currents:],
                            ]
                            item["circulation_operator"] = circulation.tolist()
                            item["enclosed_current_operator"] = enclosed.tolist()
                            item["potential_circulation"] = (
                                "zero analytically; current contour quadrature reused"
                            )
                            for name in ("state", "rate"):
                                amplitudes = data[name]
                                item[name] = dict(
                                    circulation=(amplitudes @ circulation).tolist(),
                                    enclosed_current=(amplitudes @ enclosed).tolist(),
                                    defect=(amplitudes @ (circulation - enclosed)).tolist(),
                                )
                            checks.append(item)
                    else:
                        checks = interface_current_checks(
                            field,
                            geometries,
                            data,
                            order=args.source_order,
                            radial_degree=common["radial_degree"],
                            longitude_degree=common["longitude_degree"],
                        )
                else:
                    checks, probe_fields = differential_checks(
                        field,
                        geometries,
                        data,
                        order=args.source_order,
                        step=args.difference_step,
                        trace_degree=options["trace_degree"],
                        lower_current_method=options["lower_current"],
                        probe_fields=probe_fields,
                        **common,
                    )
            args.output.write_text(
                json.dumps(
                    dict(
                        full_model_accepted=False,
                        history=str(args.check_history),
                        history_sha256=hashlib.sha256(args.check_history.read_bytes()).hexdigest(),
                        **metadata,
                        **(
                            {
                                key: options.get(key, False)
                                for key in ("transmission_lifting", "grazing_lifting")
                            }
                            if not args.interfaces_only
                            else {}
                        ),
                        checks=checks,
                        elapsed_seconds=perf_counter() - started,
                    ),
                    indent=2,
                )
                + "\n"
            )
            if probe_fields is not None:
                np.savez_compressed(args.output.with_suffix(".npz"), **probe_fields)
            return
        tables = {}
        reused = args.reuse_fields or args.reuse_volume
        if reused:
            previous_options = json.loads(reused.read_text())["options"]
            keys = ("source_order", "radial_degree", "longitude_degree")
            if args.reuse_fields:
                keys += ("order", "longitudes")
            for key in keys:
                setattr(args, key, previous_options[key])
            with np.load(reused.with_suffix(".npz")) as data:
                coordinates, balance = data["coordinates"], data["balance"]
                tables = {
                    domain: {
                        key: data[f"samples_{domain}_{key}"]
                        for key in ("points", "labels", "weights", "region", "leg", "magnetic")
                    }
                    for domain in (
                        ("inner", "upper", "volume") if args.reuse_fields else ("volume",)
                    )
                }
                if (
                    args.reuse_fields
                    and "samples_inner_sheet_current" in data
                    and previous_options.get("lower_endpoint_rule") == "graded-normal-duffy"
                ):
                    tables["inner"]["sheet_current"] = data["samples_inner_sheet_current"]
                for domain in tables:
                    key = f"samples_{domain}_footprint_potential"
                    if (
                        key in data
                        and previous_options.get("transmission_lifting", False)
                        == args.transmission_lifting
                        and previous_options.get("grazing_lifting", False) == args.grazing_lifting
                    ):
                        tables[domain]["footprint_potential"] = data[key]
        else:
            coordinates, balance = current_coordinates(
                geometries,
                radial_degree=args.radial_degree,
                longitude_degree=args.longitude_degree,
            )
        for domain in ("inner", "upper", "volume"):
            if domain not in tables:
                table = chart_quadrature(
                    geometries, domain, order=args.order, longitudes=args.longitudes
                )
                print(f"{domain}: {len(table['points'])} observation points", flush=True)
                table["magnetic"] = current_field_array(
                    geometries,
                    table,
                    order=args.source_order,
                    radial_degree=args.radial_degree,
                    longitude_degree=args.longitude_degree,
                    progress=True,
                    checkpoint=args.output.with_suffix(f".{domain}.npz"),
                )
                tables[domain] = table
        if args.lower_current == "direct" and "sheet_current" not in tables["inner"]:
            tables["inner"]["sheet_current"] = lower_sheet_current_array(
                geometries,
                tables["inner"],
                order=args.source_order,
                radial_degree=args.radial_degree,
                longitude_degree=args.longitude_degree,
            )
        if args.footprint_potentials:
            for domain, table in tables.items():
                if "footprint_potential" not in table:
                    table["footprint_potential"], error = lower_potential_array(
                        field,
                        geometries,
                        table,
                        order=args.source_order,
                        radial_degree=args.radial_degree,
                        longitude_degree=args.longitude_degree,
                        inner_trace=domain == "inner",
                        transmission_lifting=args.transmission_lifting,
                        grazing_lifting=args.grazing_lifting,
                        progress=True,
                    )
                    print(
                        f"{domain} footprint potential quadrature error: {error:.3g}", flush=True
                    )
        assembly = assemble_source_system(
            field,
            tables,
            coordinates,
            normal_degree=args.normal_degree,
            trace_degree=args.trace_degree,
            footprint_potentials=args.footprint_potentials,
            lower_current=tables["inner"]["sheet_current"]
            if args.lower_current == "direct"
            else None,
        )
        times = np.array([0.0, 1.0, 5.0, 20.0, 60.0])
        if args.transmission_lifting:
            # This particular lifting enforces the interface condition.
            # Only the singular residues are forced by that condition;
            # tying whole cap profiles also restricts bounded freedom.
            # See check_igrf_regular_cap for that bounded freedom.
            # Keep expanded coordinates for magnetic diagnostics.
            extra = tables["inner"]["footprint_potential"].shape[-1]
            low = int(assembly["potential_count"]) - extra
            size = len(assembly["H"]) - extra
            T = np.zeros((size + extra, size))
            T[:low, :low] = np.eye(low)
            T[low : low + extra, low:] = coordinates[-extra:]
            T[low + extra :, low:] = np.eye(coordinates.shape[1])
            reduced = dict(
                H=T.T @ assembly["H"] @ T, D=T.T @ assembly["D"] @ T, f=T.T @ assembly["f"]
            )
            evolution = np.linalg.solve(
                reduced["H"], -np.column_stack((reduced["D"], reduced["f"]))
            )
            reduced.update(A=evolution[:, :-1], forcing=evolution[:, -1])
            state, rate = trajectory(reduced, times)
            state, rate = state @ T.T, rate @ T.T
            del assembly["A"], assembly["forcing"]
            assembly.update(
                evolution_coordinates=T, reduced_A=reduced["A"], reduced_forcing=reduced["forcing"]
            )
        else:
            state, rate = trajectory(assembly, times)
        inner = tables["inner"]
        normal_residual = assembly["inner_normal_residual"] @ state.T
        norm = np.linalg.norm(np.einsum("pck,tk->pct", assembly["inner_magnetic"], state), axis=1)
        trace_error = np.sqrt(
            np.einsum("pt,p->t", normal_residual**2, inner["weights"])
            / np.einsum("pt,p->t", norm**2, inner["weights"])
        )
        current_start = int(assembly["potential_count"])
        current_residual = (
            assembly["inner_normal_residual"][:, current_start:] @ state[:, current_start:].T
        )
        current_trace_error = np.sqrt(
            np.einsum("pt,p->t", current_residual**2, inner["weights"])
            / np.einsum("pt,p->t", norm**2, inner["weights"])
        )
        report = dict(
            full_model_accepted=False,
            options=dict(
                {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                lower_endpoint_rule="graded-normal-duffy",
            ),
            status="experimental; independent physical acceptance required",
            times=times.tolist(),
            state=state.tolist(),
            rate=rate.tolist(),
            state_size=len(assembly["H"]),
            evolved_size=size if args.transmission_lifting else len(assembly["H"]),
            energy=energy_check(assembly, state, rate, times),
            inner_normal_trace_relative=trace_error.tolist(),
            inner_current_energy_trace_relative=current_trace_error.tolist(),
            normal_trace_scope=(
                "Full normal-trace SH projection error is diagnostic only for footprint potentials; "
                "their energy uses the untruncated Green form. Only current--current lower-ball "
                "energy retains the declared SH projection."
            ),
            current_balance_defect=float(
                np.linalg.norm(balance @ coordinates) / np.linalg.norm(balance)
            ),
            quadrature_measures={key: float(t["weights"].sum()) for key, t in tables.items()},
            energy_eigenvalues=np.linalg.eigvalsh(assembly["H"]).tolist(),
            elapsed_seconds=perf_counter() - started,
        )
        if args.reference:
            previous = json.loads(args.reference.read_text())
            for option in (
                "radial_degree",
                "longitude_degree",
                "normal_degree",
                "trace_degree",
                "lower_current",
                "footprint_potentials",
                "transmission_lifting",
                "grazing_lifting",
            ):
                previous_value = (
                    previous["options"].get(option, False)
                    if option
                    in ("footprint_potentials", "transmission_lifting", "grazing_lifting")
                    else previous["options"][option]
                )
                if previous_value != getattr(args, option):
                    raise ValueError(
                        "Same-trajectory checks require identical physical coordinates and lower trace space."
                    )
            report["independent_energy_on_reference"] = energy_check(
                assembly,
                np.array(previous["state"]),
                np.array(previous["rate"]),
                np.array(previous["times"]),
            )
            difference = state - np.array(previous["state"])
            report["trajectory_change_energy_norm"] = np.sqrt(
                np.einsum("ti,ij,tj->t", difference, assembly["H"], difference)
                / np.einsum("ti,ij,tj->t", state, assembly["H"], state)
            ).tolist()
        arrays = {
            f"samples_{domain}_{key}": value
            for domain, table in tables.items()
            for key, value in table.items()
        }
        arrays.update(assembly)
        arrays.update(
            coordinates=coordinates, balance=balance, state=state, rate=rate, times=times
        )
        np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
        report["source_sha256"] = source_hashes
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps(
                {
                    key: report[key]
                    for key in ("state_size", "inner_normal_trace_relative", "elapsed_seconds")
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
