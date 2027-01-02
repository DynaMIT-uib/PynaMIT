"""Dong SC replay. Local archive inputs, SI units.

Use MAGE magnetic and electric traces on the terminal surface.
The magnetic jump already represents the exterior field. Do not add a
second incident time series to the ground prediction.
"""

from typing import NamedTuple

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0
from scipy.interpolate import interp1d

from experiments.gap_native.continuity_return import SEP
from experiments.gap_native.global_fields import (
    RE,
    RI,
    background,
    geometry,
    interior_coefficients,
)
from experiments.gap_native.global_induction import assemble, diagnose, solve, with_reference
from experiments.gap_native.lower_density import tie_snapshot
from experiments.gap_native.mage_validation import vacuum_modes
from experiments.gap_native.matched_study import TOP, delays
from experiments.gap_native.reduced import discretization
from experiments.gap_native.surface_modes import current_trace
from pynamit.simulation.electrodynamics.gap_tubes import _direction

RM = 2.98 * RE
EPOCH = 2011 + 296.75 / 365
TIMES = np.arange(1500, 2101, 10)


class Surface(NamedTuple):
    """Geometry and integration weights at the terminal samples."""

    xyz: np.ndarray  # in Earth radii
    tangents: np.ndarray  # two surface derivatives in metres
    jump: np.ndarray
    normal: np.ndarray
    area: np.ndarray  # includes quadrature
    line: np.ndarray


def surface(chart, leg):
    """Outward surface geometry on either cap of the matched cut."""
    q, L, angle = leg["q"], leg["apex"], leg["knots"][:, -1]
    cols = len(chart["phi"])
    r = L / RI * np.cos(angle) ** 2
    e, er, ea, ep = [
        v.reshape(-1, 3)
        for v in _direction(chart, leg["side"], r.reshape(-1, cols), angle.reshape(-1, cols))
    ]
    radial = e + r[:, None] * er
    along = 2 * np.tan(angle[:, None]) * radial - ea
    slope = np.pi * np.tan(q * np.pi / 2)
    # Differentiate sin²(angle) = (1 - RM/L) [1 - (1-z)^3].
    z = np.minimum((L - RM) / (TOP - RM), 1.0) ** 5
    derivative = slope * (RM / L * z * (3 - 3 * z + z**2) + 15 * z * (1 - z) ** 2)
    da = derivative / np.sin(2 * angle)
    x = (RI * r)[:, None, None] * np.stack(
        (slope[:, None] * radial - da[:, None] * along, ep), axis=1
    )
    t = along / np.linalg.norm(along, axis=1, keepdims=True)
    normal = np.cross(x[:, 0], x[:, 1])
    sign = np.sign((normal * t).sum(axis=-1))
    area = np.linalg.norm(normal, axis=1)
    normal *= (sign / area)[:, None]
    np.testing.assert_allclose(np.sum(normal * t, axis=1) * area, leg["top_area"], rtol=2e-7)
    # If Xq × Xphi = sign * N then N × H = Xq Iq + Xphi Iphi.
    jump = sign[:, None, None] * np.stack((-x[:, 1], x[:, 0]), axis=1) / MU0
    return Surface((RI / RE * r)[:, None] * e, x, jump, normal, area * leg["weight"], t)


def terminals(chart, rows=18):
    """Use the solver quadrature without diagnostic probes."""
    caps = []
    for side in (1, -1):
        leg = geometry(chart, RM, rows, 2, True, side, arc_top=TOP, separatrix=SEP)
        caps.append(surface(chart, leg))
    return Surface(*(np.concatenate(pair) for pair in zip(*caps, strict=True)))


def continuation(mesh, db, points, degree):
    """Exterior Neumann solution in decaying solid harmonics.

    Green's identity tests the normal flux against the potential U,
    with n pointing into the exterior. For M = -grad U of degree l,
    x.M = (l+1) U. Evaluate both grids together so the radius used
    to normalize each harmonic is identical.
    """
    xyz = np.vstack((mesh.xyz, points))
    modes = vacuum_modes(xyz, degree)
    source, target = np.split(modes, [len(mesh.xyz)])
    n = np.asarray(SHBasis(degree, degree).n)
    u = np.einsum("ijk,ij->ik", source, mesh.xyz) / (n + 1)
    h = np.einsum("ijk,ij->ik", source, mesh.normal)
    bn = np.einsum("tij,ij->it", db, mesh.normal)
    w = mesh.area / mesh.area.sum()
    test = u.T * w
    gram = test @ h
    # Quadrature breaks exact symmetry. Check the energy, then
    # retain the same discrete moments on both sides so a pure
    # vacuum field generates no spurious boundary current.
    try:
        np.linalg.cholesky((gram + gram.T) / 2)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Refine the surface quadrature for this degree.") from exc
    coef = np.linalg.solve(gram, test @ bn)
    fit = np.einsum("ijk,kt->tij", target, coef)
    norm = np.linalg.norm(np.sqrt(w[:, None]) * np.diff(bn))
    error = np.linalg.norm(np.sqrt(w[:, None]) * np.diff(bn - h @ coef))
    return fit, error / norm if norm else np.nan


def reference(mesh, db, electric, degree=8, *, quadrature=None):
    """Refer both caps to one vacuum field on a shared quadrature.

    Tangential E is continuous. Enforce ideality along the model
    line by changing only the normal component, which drops out
    against the actual surface tangents. No grazing division.
    """
    source, field = (mesh, db) if quadrature is None else quadrature
    fit, error = continuation(source, field, mesh.xyz, degree)

    def pullback(operator, field):
        return np.einsum("ijk,tik->tij", operator, field).reshape(len(field), 2, -1, 2)

    return pullback(-mesh.tangents, electric), pullback(mesh.jump, db - fit), error


def contour(times, data, dt=5, period=960, damping=8):
    """Use trapezoidal quadrature with linear input interpolation.

    Subtract the first sample for a zero initial perturbation. A radius
    strictly inside the unit disk gives Re s > 0 even at Nyquist.
    """
    n = round(period / dt)
    knots = np.arange(times[0], times[-1] + dt / 2, dt)
    if n <= len(knots) or not np.isclose(knots[-1], times[-1]):
        raise ValueError("Cover the complete record with an integral number of steps and pad it.")
    factor = np.exp(-damping * np.arange(len(knots)) / n)
    z = np.exp((-damping - 2j * np.pi * np.arange(n // 2 + 1)) / n)
    s = (2 / dt) * (1 - z) / (1 + z)

    def transform(a):
        history = interp1d(times, a - a[0], axis=0)(knots)
        return np.fft.rfft(history * factor.reshape((-1,) + (1,) * (a.ndim - 1)), n=n, axis=0)

    def recover(x):
        damped = np.fft.irfft(x, n=n, axis=0)[: len(knots)]
        return damped / factor.reshape((-1,) + (1,) * (damped.ndim - 1))

    return knots, s, [transform(a) for a in data], recover


def _ground_columns(space, degree, order):
    """Keep full radial resolution in the core and one test outside.

    In the direct shell basis u = sqrt(r) psi the continuation of
    a ground harmonic is exp(-(n+1/2) log r). Nodal interpolation
    represents it exactly with zero bubbles. Preserve the radial
    monopole, all cap modes and all inner trace values.
    """
    from scipy.sparse import coo_matrix, eye

    base = space.get("base", space)
    if "shell_rule" not in base:
        raise ValueError("Use direct radial shell quadrature.")
    edges = base["shell_edges"]
    n, m = np.asarray(base["basis"].n), np.asarray(base["basis"].m)
    if not (1 <= degree <= n.max() and 0 <= order <= min(degree, m.max())):
        raise ValueError("Choose a core within the assembled angular basis.")
    k = len(n)
    core = (n <= degree) & (m <= order)
    keep = np.ones(space["low"].shape[1], dtype=bool)
    keep[k : (2 * len(edges) - 1) * k] = np.tile(core, 2 * (len(edges) - 1))
    trial = eye(len(keep), format="csc")[:, keep]
    high = np.flatnonzero(~core)
    rows = k * np.arange(1, len(edges))[:, None] + high
    values = np.exp(-edges[1:, None] * (n[high] + 0.5))
    cols = np.broadcast_to(high, rows.shape)
    return trial + coo_matrix((values.ravel(), (rows.ravel(), cols.ravel())), shape=trial.shape)


def _project(model, trial):
    """Restrict magnetic work on both sides for the replay only."""
    from scipy.sparse import block_diag, eye

    space = model["space"]
    transform = block_diag((trial, eye(len(model["f"]))), format="csc")
    h = transform.T @ (model["H"] @ transform)
    legs = []
    for leg in model["legs"]:
        b = leg["B"]
        reduced = (b.reshape(-1, trial.shape[0]) @ trial).reshape(*b.shape[:2], -1)
        legs.append(dict(leg, B=reduced))
    return dict(model, H=h, legs=legs, space=dict(space, low=space["low"] @ trial))


def incident_reference(model, s, delay, voltage, current):
    """Infer the source conditional on the assumed exterior.

    In the terminal power coordinates a leaves the interior, b enters.
    For a prescribed launch the local reflection is zero. Apply exactly
    the coupled shear and fast operators to obtain S a.
    Encode g = b - S a with zero launch so that with_reference
    imposes b_new = g + S_new a_new even when the return law changes.
    """
    caps = model["legs"][2:]
    delay = np.asarray(delay)
    if delay.shape != caps[0]["w"].shape or not np.isrealobj(delay) or not np.all(delay >= 0):
        raise ValueError("Give nonnegative travel seconds per cap ray, or +inf for escape.")
    root = np.linalg.cholesky(np.stack([leg["terminal"] for leg in caps]))
    transpose = root.swapaxes(-1, -2)
    v = np.linalg.solve(root, voltage[..., None])
    u = transpose @ current[..., None]
    a, b = (v + u) / 2, (v - u) / 2
    d = np.zeros((len(delay), 1, 1), complex)
    keep = np.isfinite(delay)
    d[keep, 0, 0] = np.exp(-s * delay[keep])
    returned = d * a[::-1]
    if "fast" in model:
        from experiments.gap_native.fast_exterior import separate_return

        returned = separate_return(
            model["fast"], s, caps[0]["w"], d, a, np.zeros_like(root), returned
        )
    g = b - returned
    return (root @ g)[..., 0], np.linalg.solve(transpose, -g)[..., 0]


def replay(
    model,
    times,
    voltage,
    current,
    *,
    delay_scale=1,
    infer_delay_scale=None,
    core=None,
    **inversion,
):
    """Geographic Schmidt Br coefficients (nT) at RE.

    With trace_modes, recover br from the solved currents and
    retain trial_br for comparison. Omitted harmonics are zero
    in br. The optional (degree, order) core compresses only
    the magnetic gradients during the solve.

    By default anchor the exterior at the archived terminal pair.
    To hold its inferred source fixed, set infer_delay_scale to
    the original positive delay multiplier. In either case use
    delay_scale=None for escape of shear waves in the new solve.
    """
    if core is not None:
        model = _project(model, _ground_columns(model["space"], *core))
    knots, frequencies, (v, i), recover = contour(times, [voltage, current], **inversion)
    nominal = delays(model)
    source_delay = None
    if infer_delay_scale is not None:
        if not np.isfinite(infer_delay_scale) or infer_delay_scale <= 0:
            raise ValueError("Infer the source with a finite positive delay scale.")
        source_delay = nominal * infer_delay_scale
    delay = np.full_like(nominal, np.inf) if delay_scale is None else nominal * delay_scale
    space = model["space"]
    degree = np.asarray(space["interior_basis"].n)
    radial = -1e9 * MU0 / RI * degree * (RE / RI) ** (degree - 1)
    fields, work, moments = [], [], []
    trace = space.get("trace_basis")
    if trace is not None:
        order = np.asarray(space["interior_basis"].m)
        keep = (degree <= max(trace.n)) & (order <= max(trace.m))
    for s, v0, i0 in zip(frequencies, v, i, strict=True):
        if source_delay is not None:
            v0, i0 = incident_reference(model, s, source_delay, v0, i0)
        driven = with_reference(model, v0, i0)
        state = solve(driven, s, return_time=delay)
        work.append(diagnose(driven, state, s)["error"])
        fields.append(radial * interior_coefficients(space, state["z"]))
        if trace is not None:
            moments.append(radial[keep] * current_trace(driven, state))
    result = dict(times=knots, br=recover(np.stack(fields)), work=np.max(work))
    if trace is not None:
        result["trial_br"] = result["br"]
        result["br"] = np.zeros_like(result["trial_br"])
        result["br"][:, keep] = recover(np.stack(moments))
    return result


def _terminal_state(volume, p, dipole):
    """Continue Cartesian fields to the SM X axis on a terminal cut.

    Below the first ring of cell centres the meridional triangulation
    can span large radial distances even when it returns finite values.
    At fixed X join the first ring linearly to its azimuthal mean.
    Interpolate only the magnetic perturbation, then restore the dipole.
    """
    state = volume.values(p, full=True)
    x, radius = volume.first_ring.T
    edge = np.interp(p[:, 0], x, radius, left=np.nan, right=np.nan)
    rho = np.hypot(p[:, 1], p[:, 2])
    inside = rho < edge
    if not inside.any():
        return state

    q = p[inside]
    # A full turn starting at the requested azimuth has exactly the
    # native mean for the periodic piecewise-linear interpolant.
    count = volume.data.shape[1]
    phi = np.arctan2(q[:, 2], q[:, 1])[:, None] + 2 * np.pi * np.arange(count) / count
    ring = np.empty((*phi.shape, 3))
    ring[:, :, 0] = q[:, :1]
    ring[:, :, 1] = edge[inside, None] * np.cos(phi)
    ring[:, :, 2] = edge[inside, None] * np.sin(phi)
    points = ring.reshape(-1, 3)
    samples = volume.values(points, full=True)
    samples[:, :3] -= dipole(points)
    samples = samples.reshape(len(q), count, -1)
    a = (rho[inside] / edge[inside])[:, None]
    state[inside] = a * samples[:, 0] + (1 - a) * samples.mean(axis=1)
    state[inside, :3] += dipole(q)
    return state


def dong_fields(points_re, times, source):
    """Geographic perturbation (T) and MHD electric field (V/m)."""
    from datetime import datetime, timedelta

    import h5py

    from experiments.gap_native.mage_return_paths import Volume
    from pynamit.geomagnetism.kaiju_geopack import kaiju_geopack_sm
    from pynamit.workflows.mage.gamera import (
        GameraBoundaryReader,
        _datetime_from_mjd,
        _h5_text,
        _kaiju_sm_transform_time,
    )

    with GameraBoundaryReader(source) as gam:
        mjd = dict(zip(gam.steps, gam.mjd, strict=True))
    db = np.empty((len(times), len(points_re), 3))
    electric = np.empty_like(db)
    with h5py.File(sorted(source.glob("msphere_*.gam.h5"))[0]) as file:
        for j, second in enumerate(times):
            step = 1098 + int(second // 10)
            stamp = _datetime_from_mjd(mjd[step])
            expected = datetime(2011, 10, 24, 18) + timedelta(seconds=int(second))
            if abs((stamp.replace(tzinfo=None) - expected).total_seconds()) > 1.0:
                raise ValueError(f"Unexpected GAMERA timestamp {stamp} at step {step}.")
            g = file[f"Step#{step}"]
            for key, unit in [("B", "nT"), ("V", "km/s")]:
                if any(_h5_text(g[key + axis].attrs["Units"]) != unit for axis in "xyz"):
                    raise ValueError(f"Unexpected {key} unit.")
            rot = kaiju_geopack_sm(_kaiju_sm_transform_time(stamp)).sm_to_geo_matrix
            volume = Volume(source, step)
            p = (points_re @ rot) * (RE / volume.re)

            def dipole(point, moment=volume.moment):
                r = np.linalg.norm(point, axis=1, keepdims=True)
                return moment / r**3 * (3 * point[:, 2:] * point / r**2 - [0, 0, 1])

            state = _terminal_state(volume, p, dipole)
            if not np.isfinite(state).all():
                raise ValueError("Incomplete coverage of terminal surface.")
            bg = dipole(p)
            db[j] = ((state[:, :3] - bg) @ rot.T) * 1e-9
            electric[j] = (np.cross(state[:, :3], state[:, 5:]) @ rot.T) * 1e-6
    return db, electric


def faraday(mesh, db, electric, times):
    """Degree-one moment of Faraday's law on the fixed shaped cut."""
    xyz, normal, area = mesh.xyz, mesh.normal, mesh.area
    dt = times[2:] - times[:-2]
    rate = (db[2:] - db[:-2]) / dt[:, None, None]
    lhs = np.einsum("ni,tni->tn", normal, rate) @ (area[:, None] * xyz * RE)
    # Compare ideal E and its transverse projection.
    t = mesh.line
    transverse = electric - np.sum(electric * t, axis=-1, keepdims=True) * t
    select = (times[1:-1] >= 1800) & (times[1:-1] <= 1980)
    a = lhs[select]
    out = {}
    for name, e in (("raw", electric), ("projected", transverse)):
        b = np.einsum("tni,n->ti", np.cross(e[1:-1], normal), area)[select]
        out[name] = dict(
            relative=np.linalg.norm(b - a) / np.linalg.norm(a),
            ratio=np.linalg.norm(b) / np.linalg.norm(a),
            alignment=np.vdot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)),
        )
    return out


def conductances(path, index=149, *, floor=True):
    """Interpolate one snapshot of sheet conductances."""
    from types import SimpleNamespace

    import h5py

    from pynamit.workflows.mage.tiegcm import _apply_conductance_floor, _integrate_tiegcm_step

    with h5py.File(path) as f:
        lat, lon = f["lat"][:], f["lon"][:]
        fields = _integrate_tiegcm_step(SimpleNamespace(variables=f), index)
    p, h = fields["SP"], fields["SH"]
    if floor:
        p, h = _apply_conductance_floor(p, h)
    return _sheet_interpolator(lat, lon, p, h)


def _sheet_interpolator(lat, lon, p, h):
    from scipy.interpolate import RegularGridInterpolator

    values = np.stack((p, h), axis=-1)
    grid = (lat, np.r_[lon, lon[0] + 360])
    interpolate = RegularGridInterpolator(grid, np.concatenate((values, values[:, :1]), axis=1))

    def evaluate(theta, phi):
        x = np.clip(90 - theta, lat[0], lat[-1])
        y = (phi - lon[0]) % 360 + lon[0]
        return interpolate((x, y)).T

    return evaluate


def study(archive, output, *, uniform=False, trace_modes=None):
    """Replay one conductance scenario and its paired controls.

    The archive contains the original GAMERA tiles and TIE-GCM file.
    This writes predictions only. Observations enter later in sc_ground.
    """
    output.mkdir(parents=True, exist_ok=True)
    chart = background("igrf", 24, epoch=EPOCH)
    mesh = terminals(chart)
    quad = terminals(chart, rows=36)
    fields, e = dong_fields(np.vstack((mesh.xyz, quad.xyz)), TIMES, archive)
    db, quad_db = np.split(fields, [len(mesh.xyz)], axis=1)
    electric = e[:, : len(mesh.xyz)]
    print("Faraday moments", faraday(mesh, db, electric, TIMES))
    tie = archive / "11OcA_sech_tie_2011-10-24T18-00-10_2011-10-24T19-00-00.nc"
    snapshot = tie_snapshot(tie, index=149)
    sheet = None if uniform else conductances(tie)
    inputs = {k: reference(mesh, db, electric, k, quadrature=(quad, quad_db)) for k in (8, 11)}
    for k, (_, _, error) in inputs.items():
        print("Normal increment residual", k, error)

    def build(profiles, *, speed=1e6, degree=6, order=4):
        return assemble(
            chart,
            **discretization(degree, order),
            order=profiles,
            speed=0,
            terminal_speed=speed,
            trace_modes=trace_modes,
            snapshot=snapshot if profiles else None,
            conductance=sheet,
        )

    def run(label, model, *, degree=8, scale=1, dt=5):
        v, i, _ = inputs[degree]
        result = replay(model, TIMES, v, i, dt=dt, delay_scale=scale)
        np.savez(output / f"{label}.npz", **result)
        print(label, "maximum relative work error", result["work"], flush=True)

    for profiles in (0, 2, 4):
        model = build(profiles)
        run(str(profiles), model)
        if profiles in (0, 2):
            run(f"{profiles}_escape", model, scale=None)
            run(f"{profiles}_projection", model, degree=11)
        if profiles == 0 and not uniform:
            run("0_half_step", model, dt=2.5)
        if profiles == 2:
            run("2_shear", {k: v for k, v in model.items() if k != "fast"})
            run("2_half_step", model, dt=2.5)
            if uniform:
                run("2_double", model, scale=2)
    if not uniform:
        run("2_low", build(2, speed=5e5))
        run("2_high", build(2, speed=2e6))
        for order in (0, 2):
            run(f"{order}_fine", build(order, degree=8, order=5))
