"""One-sided ionospheric currents and electric fields at the footprint.

For a fixed separator carrying no line of magnetic flux, distributional
surface Faraday requires [E].tau=0. Sheet current conservation requires
[K].nu=-dI_sheet/dl. Brackets mean upper-connected minus closed; nu
points to increasing apex radius and tau to increasing apex longitude.
Evaluate the saved one-sided splines at their actual endpoints. No
sampling distance, magnetic cutoff or electric fitting sets either jump.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe.constants import MU0
from numpy.polynomial import chebyshev as cheb
from scripts.tools.observe_coupled_fields import CurrentBasis, boundary_fields, load_tube_geometry

# isort: split
from closed_hodge_check import dual_vectors, hodge_fields
from magnetic_fields import read_arrays
from scripts.tools.check_igrf_currents import INNER, OUTER, apex_sphere_samples
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_sheet_geometry


def footprint_frame(chart, longitude):
    """Evaluate X, X_u, X_v at the sheet without dividing zero by zero.

    The fitted geometry has X_a = u_a = 0 at the lower footprint.
    Therefore X_u = X_aa/u_aa, on each side separately. Differentiate
    the same normalized Fourier/Chebyshev direction used for tracing.
    Return X_a as a check on that endpoint condition.
    """
    cap = chart["region"] == "cap"
    c = chart["coefficients"].sum(axis=1)
    phase = np.exp(1j * longitude[:, None] * chart["orders"])
    end = 4 / np.pi
    modes = [
        cheb.chebval(-1 if cap else 1, cheb.chebder(c, m=i, axis=0)) * end**i for i in range(3)
    ]
    d, da, daa, dv = (
        np.einsum("vm,mlc->vlc", phase, y).real
        for y in (*modes, 1j * chart["orders"][:, None, None] * modes[0])
    )
    size = np.linalg.norm(d, axis=-1, keepdims=True)
    n = d / size
    radial_a = np.sum(n * da, axis=-1, keepdims=True)
    na = (da - n * radial_a) / size
    naa = (daa - n * np.sum(n * daa, axis=-1, keepdims=True) - 2 * radial_a * na) / size
    naa -= n * np.sum(na**2, axis=-1, keepdims=True)
    nv = (dv - n * np.sum(n * dv, axis=-1, keepdims=True)) / size
    uaa = 2 * OUTER if cap else -2 * (OUTER - INNER)
    return INNER * n, INNER * naa / uaa, INNER * nv, INNER * na


def traced_footprint(field, longitude, step):
    """Differentiate independent IGRF intersections at fixed radius."""
    u = np.tile(OUTER + step * np.array([0, -1, 1, 0, 0]), len(longitude))
    v = (longitude[:, None] + step * np.array([0, 0, 0, -1, 1])).ravel()
    x, _, _ = apex_sphere_samples(field, u, v, INNER, rtol=2e-12)
    x = x.reshape(2, len(longitude), 5, 3).transpose(1, 0, 2, 3)
    return (
        x[:, :, 0],
        (x[:, :, 2] - x[:, :, 1]) / (2 * step),
        (x[:, :, 4] - x[:, :, 3]) / (2 * step),
    )


def endpoint_currents(saved, options, frame, longitude, region):
    """Evaluate the source and free Hodge currents at q=0 or 1."""
    x, xu, xv = frame
    cap = region == "cap"
    # q=1-sqrt(R/u) on the caps, q=sqrt(R(u-a)/(u(R-a))) below.
    du_dq = 2 * OUTER if cap else 2 * OUTER * (OUTER - INNER) / INNER
    tab = dict(
        points=x.reshape(-1, 3),
        surface_jacobian=np.stack((du_dq * xu, xv), axis=-2).reshape(-1, 2, 3),
        labels=np.column_stack((np.full(x.size // 3, 0 if cap else 1), np.repeat(longitude, 2))),
        leg=np.tile([0, 1], len(longitude)),
        region=np.full(x.size // 3, cap),
    )

    def in_q(q, _):
        return q, np.ones_like(q)

    k, m, _, _, p = options["lower_source"]
    ks, ms, ps = options["lower_scalar"]
    co = saved["lower_source"]
    _, cf, df = hodge_fields(co.reshape(*co.shape[:2], -1), tab, k, m, degree=p, coordinate=in_q)
    free = np.concatenate((saved["lower_scalar"], saved["lower_scalar_rate"]), axis=-1)
    _, _, rot = hodge_fields(
        np.concatenate((np.zeros_like(free), free), axis=-1),
        tab,
        ks,
        ms,
        degree=ps,
        coordinate=in_q,
    )
    return tuple(a.reshape(*x.shape, -1) for a in (cf, df, rot))


def footprint_balance(frames, saved, tr, geo, field, v, sigma):
    """Return signed, same-point current and electric transmission."""
    x, xu, xv = frames[0]
    tau = xv / np.linalg.norm(xv, axis=-1, keepdims=True)
    gu = dual_vectors(np.stack((xu, xv), axis=-2))[0][..., 0, :]
    nu = gu / np.linalg.norm(gu, axis=-1, keepdims=True)
    coeff = tr["units"]["magnetic_scale_T"]
    kunit, eunit = coeff / MU0, coeff * tr["units"]["reference_radius_m"]
    # The ring flux F is the physical current per apex longitude for
    # unit sigma. Dividing by |X_v| gives current per footprint length.
    sheet = tube_sheet_geometry(geo["cap"])
    F = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
    required = -(F[:, None] * [1, -1] / np.linalg.norm(xv, axis=-1))[..., None] * sigma
    xr = x.reshape(-1, 3)
    n = x / INNER
    br = np.sum(field(xr)[0].reshape(x.shape) * n, axis=-1)
    via_B = -br[..., None] * sigma / np.linalg.norm(gu, axis=-1, keepdims=True)
    parts = np.stack(
        [
            endpoint_currents(saved, tr["options"], frame, v, reg)
            for frame, reg in zip(frames, ("closed", "cap"), strict=True)
        ]
    )
    jump = parts[1] - parts[0]
    # Ohm's load is identical on the two sides of the same point.
    _, E, _ = boundary_electric(
        field,
        xr,
        jump.sum(0).reshape(len(xr), 3, -1),
        sheet_current=jump.sum(0).reshape(len(xr), 3, -1),
    )
    Ejump = E.reshape(*x.shape, -1)
    directions = np.stack((nu, tau), axis=-1).reshape(len(xr), 3, 2)
    _, actions, _ = boundary_electric(field, xr, directions, sheet_current=directions)
    row = np.einsum("vlc,vlcd->vld", tau, actions.reshape(*x.shape, 2))
    normal = np.einsum("kvlcf,vlc->kvlf", jump, nu)
    tangent = np.einsum("kvlcf,vlc->kvlf", jump, tau)
    return dict(
        points=x,
        nu=nu,
        tau=tau,
        dlength_dv=np.linalg.norm(xv, axis=-1),
        normal_jump_parts_A_per_m=kunit * normal,
        tangent_jump_parts_A_per_m=kunit * tangent,
        required_normal_jump_A_per_m=kunit * required,
        from_B0_normal_A_per_m=kunit * via_B,
        required_tangent_jump_A_per_m=-kunit * (row[..., 0] / row[..., 1])[..., None] * required,
        normal_current_defect_A_per_m=kunit * (normal.sum(0) - required),
        electric_jump_V_per_m=eunit * Ejump,
        tangential_electric_jump_V_per_m=eunit * np.einsum("vlcf,vlc->vlf", Ejump, tau),
        tangential_electric_parts_V_per_m=eunit
        * (row[None, ..., 0, None] * normal + row[None, ..., 1, None] * tangent),
    )


def main():
    """Check the whole footprint and independently traced points."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--longitudes", type=int, default=384)
    p.add_argument("--traced", type=float, nargs="+", default=[0.7, 4.6])
    p.add_argument(
        "--offsets", type=float, nargs="+", default=[0.05, 0.025, 0.0125, 0.00625, 0.003125]
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if (
        a.output.exists()
        or a.output.suffix != ".json"
        or a.output.with_suffix(".npz").exists()
        or min(a.offsets) <= 0
    ):
        p.error("Use positive finite offsets and a fresh JSON output.")
    prov = {}
    saved, tr = read_arrays(a.trajectory.with_suffix(".npz"), prov)
    gp = Path(tr["geometry"])
    for path in (
        gp,
        Path(__file__),
        *(
            Path(fn.__code__.co_filename)
            for fn in (
                boundary_electric,
                hodge_fields,
                tube_jacobian,
                apex_sphere_samples,
                CurrentBasis.coordinates,
            )
        ),
    ):
        with path.open("rb") as stream:
            prov[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    if prov[str(gp)] != tr["provenance"][str(gp)]:
        raise ValueError("Changed trajectory geometry.")
    geo = load_tube_geometry(gp)
    field = igrf_snapshot()
    cb = CurrentBasis(geo, **tr["current_basis"]).coordinates()
    m = cb["m"]
    if a.longitudes <= 2 * max(
        m, tr["options"]["lower_source"][1], tr["options"]["lower_scalar"][1]
    ):
        p.error("Resolve the saved longitudinal source and potential spaces.")
    amp = np.column_stack((saved["amplitudes"], saved["amplitude_rates"]))
    modes = (cb["regular"][-2 * (2 * m + 1) :] @ amp).reshape(2, 2 * m + 1, -1)
    v = np.r_[2 * np.pi * np.arange(a.longitudes) / a.longitudes, a.traced]
    sigma = np.einsum(
        "vm,lmf->vlf", source_profile("sheet", np.full_like(v, OUTER), v, 0, m), modes
    )
    fit = [footprint_frame(geo[reg], v) for reg in ("closed", "cap")]
    data = footprint_balance([f[:3] for f in fit], saved, tr, geo, field, v, sigma)
    data.update(
        fitted_Xa=np.stack([f[3] for f in fit]),
        fitted_Xu=np.stack([f[1] for f in fit]),
        chart_position_difference=fit[1][0] - fit[0][0],
        chart_tangent_difference=fit[1][2] - fit[0][2],
        longitudes=v,
        times=saved["times"],
    )
    vt = np.asarray(a.traced)
    for j, step in enumerate((1e-4, 5e-5)):
        actual = traced_footprint(field, vt, step)
        result = footprint_balance(
            [actual, actual], saved, tr, geo, field, vt, sigma[a.longitudes :]
        )
        for key in (
            "normal_current_defect_A_per_m",
            "tangential_electric_jump_V_per_m",
            "from_B0_normal_A_per_m",
        ):
            data[f"traced_{j}_{key}"] = result[key]
        data[f"traced_{j}_Xu"] = actual[1]
    # Ordinary, off-curve load evaluation is an independent way to
    # approach the same one-sided limits. Report actual separation.
    unit = tr["units"]["magnetic_scale_T"] * tr["units"]["reference_radius_m"]
    finite = []
    for d in a.offsets:
        sides = []
        for reg, sign in (("closed", -1), ("cap", 1)):
            u = OUTER + sign * d
            angle = np.arcsin(
                np.sqrt((u - INNER) / (OUTER - INNER) if reg == "closed" else 1 - OUTER / u)
            )
            lab = np.column_stack((np.full_like(vt, angle), vt, np.ones_like(vt)))
            x, J = tube_jacobian(geo[reg], lab)
            tab = dict(
                points=x.reshape(-1, 3),
                labels=np.repeat(lab, 2, axis=0),
                surface_jacobian=J[:, :2].transpose(0, 2, 1, 3).reshape(-1, 2, 3),
                region=np.full(2 * len(vt), reg == "cap"),
                leg=np.tile([0, 1], len(vt)),
            )
            _, E, _ = boundary_fields(saved, tr["options"], tab, upper=False, field=field)
            sides.append((x, E.reshape(*x.shape, -1)))
        # Project into the same physical tangent as the limiting test.
        tau = data["tau"][a.longitudes :]
        finite.append(unit * np.einsum("vlc,vlcf->vlf", tau, sides[1][1] - sides[0][1]))
        data[f"separation_km_{d}"] = (
            np.linalg.norm(sides[1][0] - sides[0][0], axis=-1)
            * tr["units"]["reference_radius_m"]
            / 1000
        )
    data["finite_tangent_differences_V_per_m"] = np.stack(finite)
    dest = a.output.with_suffix(".npz")
    np.savez_compressed(dest, **data)
    with dest.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    a.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                sha256=digest,
                geometry_sha256=prov[str(gp)],
                trajectory_sha256=tr["sha256"],
                times_s=saved["times"].tolist(),
                longitudes=a.longitudes,
                traced=a.traced,
                offsets=a.offsets,
                source_parts=[
                    "source gradient",
                    "source rotated gradient",
                    "free rotated gradient",
                ],
                axes="longitude, leg, [Cartesian], fields; parts prepend their source axis. Fields are states, then rates in per-second units. Regular longitudes precede directly traced ones.",
                provenance=prov,
                full_model_accepted=False,
            ),
            indent=1,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
